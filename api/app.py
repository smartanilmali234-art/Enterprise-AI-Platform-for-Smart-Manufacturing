"""FastAPI real-time inference + streaming service for the smart factory.

Endpoints
---------
GET  /                 -> service info
GET  /health           -> liveness/readiness (model + simulator status)
GET  /metrics          -> live fleet KPIs (OEE, avg failure prob, alerts)
GET  /machines         -> latest reading + risk for every machine
GET  /machines/{id}    -> latest reading for one machine
GET  /machines/{id}/history?limit=N  -> recent telemetry for one machine
POST /machines/{id}/maintenance      -> reset a machine (simulate repair)
POST /machines/{id}/fault            -> inject a fault (demo alerts)
GET  /predict          -> batch-score the latest fleet state
GET  /stream           -> Server-Sent Events: live telemetry + inference
GET  /alerts           -> recent critical/high alerts
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

# allow running from repo root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.buffer import TelemetryBuffer
from models.features import load_model_artifact, predict_reading, risk_level
from sensors.iot_simulator import FactorySimulator, TelemetryReading

logger = logging.getLogger("smart_factory.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# --------------------------------------------------------------------------- #
# Singletons (created at startup)
# --------------------------------------------------------------------------- #
simulator: Optional[FactorySimulator] = None
model = None
buffer = TelemetryBuffer(maxlen_per_machine=300)
_state_lock = asyncio.Lock()


def _alert_for(p_fail: float, reading: dict) -> Optional[str]:
    if p_fail >= 0.7:
        return f"CRITICAL: {reading['machine_id']} failure risk {p_fail:.0%}"
    if p_fail >= 0.4:
        return f"HIGH: {reading['machine_id']} failure risk {p_fail:.0%}"
    if reading.get("energy_spike_flag"):
        return f"WARN: {reading['machine_id']} energy spike detected"
    return None


def _enrich(reading: TelemetryReading) -> dict:
    """Run live inference and attach probability / risk / alert."""
    data = reading.to_dict()
    if model is not None:
        try:
            p_fail, _label = predict_reading(model, data)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("inference failed: %s", exc)
            p_fail = 0.0
        data["failure_probability"] = round(p_fail, 4)
        data["risk_level"] = risk_level(p_fail)
        data["alert"] = _alert_for(p_fail, data)
    return data


def _tick_once() -> list[dict]:
    """Generate one fleet sample, score it, push to buffer, return enriched rows."""
    rows = []
    for reading in simulator.sample():
        enriched = _enrich(reading)
        buffer.push(enriched)
        rows.append(enriched)
    return rows


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    global simulator, model
    logger.info("Starting Smart Manufacturing API...")
    simulator = FactorySimulator(
        n_machines=12, seed=42, fault_machine_ids=["M-001", "M-005"]
    )
    try:
        model = load_model_artifact(ROOT / "models" / "model.joblib")
        logger.info("Model loaded: %s", model.metadata.get("model_type"))
    except FileNotFoundError:
        logger.warning("No model artifact found — /predict will be unavailable. Run `make train`.")
        model = None
    for _ in range(3):
        _tick_once()
    yield
    # --- shutdown ---
    logger.info("Shutting down Smart Manufacturing API.")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="Smart Manufacturing Real-Time API",
    description="Live IoT telemetry, predictive-maintenance inference & alerts",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "service": "Smart Manufacturing Real-Time API",
        "version": "1.0.0",
        "endpoints": [
            "/health", "/metrics", "/machines", "/machines/{id}",
            "/machines/{id}/history", "/predict", "/stream", "/alerts",
        ],
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "simulator": "running" if simulator else "stopped",
        "model_loaded": model is not None,
        "buffer": buffer.stats(),
    }


@app.get("/machines")
async def machines():
    return {"machines": buffer.latest()}


@app.get("/machines/{machine_id}")
async def machine(machine_id: str):
    latest = buffer.history(machine_id, limit=1)
    if not latest:
        raise HTTPException(status_code=404, detail=f"Unknown machine {machine_id}")
    return latest[-1]


@app.get("/machines/{machine_id}/history")
async def machine_history(machine_id: str, limit: int = Query(100, ge=1, le=300)):
    return {"machine_id": machine_id, "history": buffer.history(machine_id, limit)}


@app.post("/machines/{machine_id}/maintenance")
async def perform_maintenance(machine_id: str):
    if not simulator or not simulator.perform_maintenance(machine_id):
        raise HTTPException(status_code=404, detail=f"Unknown machine {machine_id}")
    return {"status": "maintenance_performed", "machine_id": machine_id}


@app.post("/machines/{machine_id}/fault")
async def inject_fault(machine_id: str, fault: str = "bearing_wear"):
    if not simulator or not simulator.inject_fault(machine_id, fault):
        raise HTTPException(status_code=404, detail=f"Unknown machine {machine_id}")
    return {"status": "fault_injected", "machine_id": machine_id, "fault": fault}


@app.get("/predict")
async def predict():
    """Batch-score the latest fleet state (live inference)."""
    latest = buffer.latest()
    if not latest:
        # generate a fresh tick if buffer empty
        latest = _tick_once()
    return {"predictions": latest, "count": len(latest)}


@app.get("/alerts")
async def alerts(limit: int = Query(50, ge=1, le=200)):
    return {"alerts": buffer.alerts(limit)}


@app.get("/metrics")
async def metrics():
    """Live fleet KPIs (OEE-style) computed from the latest readings."""
    latest = buffer.latest()
    if not latest:
        latest = _tick_once()
    n = len(latest) or 1
    avg_pfail = sum(r.get("failure_probability", 0.0) for r in latest) / n
    critical = sum(1 for r in latest if r.get("risk_level") == "Critical")
    high = sum(1 for r in latest if r.get("risk_level") == "High")
    avg_defect = sum(r.get("defect_rate_pct", 0.0) for r in latest) / n
    avg_speed = sum(r.get("line_speed_units_min", 0.0) for r in latest) / n
    # crude OEE proxy: availability x performance x quality (0-1)
    availability = 1 - (critical / n)
    performance = min(1.0, avg_speed / 100.0)
    quality = max(0.0, 1 - avg_defect / 100.0)
    oee = round(availability * performance * quality, 3)
    return {
        "machines": n,
        "avg_failure_probability": round(avg_pfail, 4),
        "critical_count": critical,
        "high_count": high,
        "avg_defect_rate_pct": round(avg_defect, 2),
        "avg_line_speed": round(avg_speed, 2),
        "oee": oee,
        "active_alerts": len(buffer.alerts(200)),
        "buffer": buffer.stats(),
    }


@app.get("/stream")
async def stream():
    """Server-Sent Events stream of live telemetry + inference."""
    async def event_generator():
        while True:
            rows = _tick_once()
            for row in rows:
                yield f"data: {json.dumps(row)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# For `uvicorn api.app:app` or direct `python -m api.app`
def main():  # pragma: no cover
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
