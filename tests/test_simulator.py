"""Tests for the IoT telemetry simulator."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensors.iot_simulator import (
    FactorySimulator,
    MachineSimulator,
    MachineType,
    TelemetryReading,
    generate_historical_dataset,
    SENSOR_FIELDS,
)


def test_machine_simulator_emits_reading():
    m = MachineSimulator("M-001", MachineType.CNC, "Line A")
    r = m.tick()
    assert isinstance(r, TelemetryReading)
    assert r.machine_id == "M-001"
    assert r.machine_type == "CNC"
    assert r.temperature_c > 0
    assert r.vibration_mm_s > 0


def test_factory_simulator_sample_count():
    sim = FactorySimulator(n_machines=10)
    batch = sim.sample()
    assert len(batch) == 10
    ids = {r.machine_id for r in batch}
    assert len(ids) == 10


def test_factory_simulator_maintenance_resets_health():
    sim = FactorySimulator(n_machines=5, fault_machine_ids=["M-001"])
    sim.sample()
    assert sim.perform_maintenance("M-001") is True
    m = sim.get("M-001")
    assert m.days_since_maintenance == 0
    assert m._degradation == 0.0
    assert sim.perform_maintenance("NOPE") is False


def test_factory_simulator_inject_fault():
    sim = FactorySimulator(n_machines=5)
    assert sim.inject_fault("M-002", "overheating") is True
    m = sim.get("M-002")
    assert m._degradation >= 0.7
    assert m._fault == "overheating"


def test_generate_historical_dataset_schema_and_labels():
    rows = generate_historical_dataset(400, seed=42)
    assert len(rows) == 400
    # every required field present
    required = SENSOR_FIELDS + [
        "machine_id", "machine_type", "production_line", "shift",
        "days_since_maintenance", "defect_rate_pct", "energy_spike_flag",
        "failure_next_7d",
    ]
    for col in required:
        assert col in rows[0], f"missing column {col}"
    # labels are binary
    labels = {r["failure_next_7d"] for r in rows}
    assert labels.issubset({0, 1})
    # both classes present (not degenerate)
    n_pos = sum(r["failure_next_7d"] for r in rows)
    assert 0 < n_pos < len(rows)


def test_stream_yields_readings():
    sim = FactorySimulator(n_machines=3)
    gen = sim.stream(interval_s=0)
    first = next(gen)
    assert isinstance(first, TelemetryReading)
