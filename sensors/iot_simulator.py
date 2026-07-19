"""Real-time IoT telemetry simulator for a smart-manufacturing shop floor.

The simulator models a fleet of machines, each producing realistic,
time-varying sensor readings (temperature, vibration, pressure, current,
humidity, line speed).  Each machine has a *health state* that degrades over
time and can be **injected** with a fault (bearing wear, overheating, over-
pressure, etc.) so the downstream predictive-maintenance model has real
signal to learn from and to raise live alerts on.

The simulator is framework-agnostic: it exposes a simple generator API
(``FactorySimulator.stream()``) that yields :class:`TelemetryReading`
dictionaries.  The FastAPI service in ``api/`` consumes this generator to
stream readings to the dashboard over Server-Sent Events.
"""
from __future__ import annotations

import math
import random
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Iterator, List, Optional


class MachineType(str, Enum):
    CNC = "CNC"
    CONVEYOR = "Conveyor"
    PRESS = "Press"
    ROBOTIC_ARM = "Robotic Arm"
    COMPRESSOR = "Compressor"


class HealthState(str, Enum):
    HEALTHY = "healthy"
    DEGRADING = "degrading"
    CRITICAL = "critical"
    FAILED = "failed"


# Baseline operating profile per machine type.
# Values are (mean, normal_noise) for each sensor.
_MACHINE_PROFILES: Dict[MachineType, Dict[str, tuple]] = {
    MachineType.CNC: {
        "temperature_c": (68.0, 4.0),
        "vibration_mm_s": (3.2, 0.6),
        "pressure_psi": (115.0, 6.0),
        "current_a": (28.0, 3.0),
        "humidity_pct": (50.0, 5.0),
        "line_speed_units_min": (85.0, 6.0),
    },
    MachineType.CONVEYOR: {
        "temperature_c": (55.0, 3.5),
        "vibration_mm_s": (2.4, 0.5),
        "pressure_psi": (90.0, 5.0),
        "current_a": (18.0, 2.0),
        "humidity_pct": (52.0, 5.0),
        "line_speed_units_min": (120.0, 8.0),
    },
    MachineType.PRESS: {
        "temperature_c": (75.0, 5.0),
        "vibration_mm_s": (5.5, 0.9),
        "pressure_psi": (140.0, 8.0),
        "current_a": (42.0, 4.0),
        "humidity_pct": (48.0, 4.0),
        "line_speed_units_min": (60.0, 5.0),
    },
    MachineType.ROBOTIC_ARM: {
        "temperature_c": (60.0, 4.0),
        "vibration_mm_s": (2.8, 0.5),
        "pressure_psi": (100.0, 5.0),
        "current_a": (24.0, 2.5),
        "humidity_pct": (50.0, 5.0),
        "line_speed_units_min": (95.0, 7.0),
    },
    MachineType.COMPRESSOR: {
        "temperature_c": (72.0, 4.5),
        "vibration_mm_s": (4.2, 0.7),
        "pressure_psi": (130.0, 7.0),
        "current_a": (35.0, 3.5),
        "humidity_pct": (46.0, 4.0),
        "line_speed_units_min": (70.0, 6.0),
    },
}

PRODUCTION_LINES = ["Line A", "Line B", "Line C"]
SHIFTS = ["Day", "Swing", "Night"]

# Sensor column order used by the ML model feature pipeline.
SENSOR_FIELDS: List[str] = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "current_a",
    "humidity_pct",
    "line_speed_units_min",
]


@dataclass
class TelemetryReading:
    """A single live telemetry sample emitted by a machine."""

    timestamp: str
    machine_id: str
    machine_type: str
    production_line: str
    shift: str
    operating_hours_per_day: float
    days_since_maintenance: int
    temperature_c: float
    vibration_mm_s: float
    pressure_psi: float
    current_a: float
    humidity_pct: float
    line_speed_units_min: float
    defect_rate_pct: float
    energy_spike_flag: int
    health_state: str
    failure_probability: float = 0.0  # filled by the inference layer
    alert: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _current_shift() -> str:
    hour = datetime.now().hour
    if 7 <= hour < 15:
        return "Day"
    if 15 <= hour < 23:
        return "Swing"
    return "Night"


class MachineSimulator:
    """Models a single machine's live sensor behaviour and health decay."""

    def __init__(
        self,
        machine_id: str,
        machine_type: MachineType,
        production_line: str,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.machine_id = machine_id
        self.machine_type = machine_type
        self.production_line = production_line
        self.profile = _MACHINE_PROFILES[machine_type]
        self.rng = rng or random.Random()
        self.operating_hours_per_day = round(self.rng.uniform(8.0, 20.0), 1)
        self.days_since_maintenance = self.rng.randint(1, 180)
        self.health_state = HealthState.HEALTHY
        # internal degradation accumulator (0 -> 1)
        self._degradation = 0.0
        self._tick = 0
        # active injected fault, if any
        self._fault: Optional[str] = None

    # -- health -----------------------------------------------------------
    def _advance_health(self) -> None:
        """Slowly degrade based on days since maintenance + noise."""
        # farther from last maintenance => faster degradation
        self._degradation += 0.0008 + 0.00006 * self.days_since_maintenance
        # inject random stress events
        if self.rng.random() < 0.02:
            self._degradation += self.rng.uniform(0.05, 0.15)
        self._degradation = min(self._degradation, 1.0)
        if self._degradation >= 0.85:
            self.health_state = HealthState.CRITICAL
        elif self._degradation >= 0.5:
            self.health_state = HealthState.DEGRADING
        else:
            self.health_state = HealthState.HEALTHY

    def perform_maintenance(self) -> None:
        """Reset machine health (used by the dashboard/API)."""
        self.days_since_maintenance = 0
        self._degradation = 0.0
        self._fault = None
        self.health_state = HealthState.HEALTHY

    def inject_fault(self, fault: str = "bearing_wear") -> None:
        """Force a degradation fault for demo / alert testing."""
        self._fault = fault
        self._degradation = max(self._degradation, 0.7)

    # -- sensor generation ------------------------------------------------
    def _sensor_value(self, key: str) -> float:
        mean, noise = self.profile[key]
        # diurnal + slow drift
        t = self._tick
        drift = math.sin(t / 35.0) * noise * 0.25
        # degradation inflates temperature, vibration, current and drops speed
        deg = self._degradation
        if key == "temperature_c":
            mean += deg * 22.0
        elif key == "vibration_mm_s":
            mean += deg * 4.5
        elif key == "current_a":
            mean += deg * 9.0
        elif key == "pressure_psi":
            mean += deg * 15.0
        elif key == "line_speed_units_min":
            mean -= deg * 25.0
        elif key == "humidity_pct":
            mean -= deg * 4.0
        # specific fault signatures
        if self._fault == "bearing_wear" and key == "vibration_mm_s":
            mean += 3.5
        elif self._fault == "overheating" and key == "temperature_c":
            mean += 18.0
        elif self._fault == "overpressure" and key == "pressure_psi":
            mean += 25.0
        value = mean + drift + self.rng.gauss(0, noise * 0.6)
        return round(max(0.0, value), 2)

    def _defect_rate(self) -> float:
        base = self.rng.uniform(2.0, 8.0)
        return round(min(35.0, base + self._degradation * 18.0), 2)

    def _energy_spike(self) -> int:
        return 1 if (self._degradation > 0.6 and self.rng.random() < 0.25) else 0

    def tick(self) -> TelemetryReading:
        """Advance the machine by one sample and return a telemetry reading."""
        self._tick += 1
        if self._tick % 10 == 0:  # ~ accumulate operating hours slowly
            self.days_since_maintenance += 0  # days tracked separately; see factory
        self._advance_health()
        reading = TelemetryReading(
            timestamp=_now_iso(),
            machine_id=self.machine_id,
            machine_type=self.machine_type.value,
            production_line=self.production_line,
            shift=_current_shift(),
            operating_hours_per_day=self.operating_hours_per_day,
            days_since_maintenance=self.days_since_maintenance,
            temperature_c=self._sensor_value("temperature_c"),
            vibration_mm_s=self._sensor_value("vibration_mm_s"),
            pressure_psi=self._sensor_value("pressure_psi"),
            current_a=self._sensor_value("current_a"),
            humidity_pct=self._sensor_value("humidity_pct"),
            line_speed_units_min=self._sensor_value("line_speed_units_min"),
            defect_rate_pct=self._defect_rate(),
            energy_spike_flag=self._energy_spike(),
            health_state=self.health_state.value,
        )
        return reading


class FactorySimulator:
    """Orchestrates a fleet of :class:`MachineSimulator` instances."""

    def __init__(
        self,
        n_machines: int = 12,
        seed: Optional[int] = 42,
        fault_machine_ids: Optional[List[str]] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.machines: List[MachineSimulator] = []
        types = list(MachineType)
        for i in range(n_machines):
            mid = f"M-{i+1:03d}"
            mtype = self.rng.choice(types)
            line = self.rng.choice(PRODUCTION_LINES)
            self.machines.append(
                MachineSimulator(mid, mtype, line, rng=random.Random(seed + i))
            )
        # optionally seed some machines with active faults for live alerts
        if fault_machine_ids:
            for mid in fault_machine_ids:
                m = self.get(mid)
                if m:
                    m.inject_fault(self.rng.choice(["bearing_wear", "overheating", "overpressure"]))

    # -- helpers ----------------------------------------------------------
    def get(self, machine_id: str) -> Optional[MachineSimulator]:
        for m in self.machines:
            if m.machine_id == machine_id:
                return m
        return None

    def perform_maintenance(self, machine_id: str) -> bool:
        m = self.get(machine_id)
        if m:
            m.perform_maintenance()
            return True
        return False

    def inject_fault(self, machine_id: str, fault: str = "bearing_wear") -> bool:
        m = self.get(machine_id)
        if m:
            m.inject_fault(fault)
            return True
        return False

    # -- streaming --------------------------------------------------------
    def sample(self) -> List[TelemetryReading]:
        """Return one telemetry reading per machine (a single 'tick')."""
        return [m.tick() for m in self.machines]

    def stream(self, interval_s: float = 1.0) -> Iterator[TelemetryReading]:
        """Yield readings forever, round-robin across the fleet, in real time."""
        while True:
            for reading in self.sample():
                yield reading
            time.sleep(interval_s)


# Convenience function used by the data-generation CLI.
def generate_historical_dataset(n_rows: int = 1200, seed: int = 42) -> List[dict]:
    """Generate a labeled historical dataset for model training.

    Each row is a snapshot of a machine.  The label ``failure_next_7d`` is
    derived from the degradation state so the model has a learnable target.
    """
    rng = random.Random(seed)
    factory = FactorySimulator(n_machines=max(8, n_rows // 100), seed=seed)
    rows: List[dict] = []
    # advance every machine a few times to spread degradation states
    for _ in range(30):
        for m in factory.machines:
            m.tick()
    # inject faults in a SMALL fraction of machines so most stay healthy
    for m in factory.machines:
        if rng.random() < 0.12:
            m.inject_fault(rng.choice(["bearing_wear", "overheating", "overpressure"]))

    produced = 0
    while produced < n_rows:
        m = rng.choice(factory.machines)
        # symmetric random walk in degradation so a healthy majority persists
        m._degradation = max(0.0, min(1.0, m._degradation + rng.gauss(0, 0.02)))
        if m._degradation >= 0.85:
            m.health_state = HealthState.CRITICAL
        elif m._degradation >= 0.5:
            m.health_state = HealthState.DEGRADING
        else:
            m.health_state = HealthState.HEALTHY
        r = m.tick()
        # label: failure likely within 7 days. A cleaner (but still noisy)
        # function of degradation so the model can learn sensor patterns.
        deg = m._degradation
        # sigmoid centered at 0.72 degradation => failures are the minority
        # (realistic for a 7-day horizon) yet still a clean learnable function
        p_fail = 1.0 / (1.0 + math.exp(-14.0 * (deg - 0.72)))
        # small label noise so the task isn't trivially separable
        p_fail = min(0.97, max(0.01, p_fail + rng.gauss(0, 0.03)))
        failure = 1 if rng.random() < p_fail else 0
        row = r.to_dict()
        row["failure_next_7d"] = failure
        # drop inference-only fields from training rows
        row.pop("failure_probability", None)
        row.pop("alert", None)
        rows.append(row)
        produced += 1
    return rows


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    sim = FactorySimulator(n_machines=5, fault_machine_ids=["M-001"])
    for i, r in enumerate(sim.stream(interval_s=1.0)):
        print(r.to_dict())
        if i > 12:
            break
