"""Integration tests for the FastAPI real-time service."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from api.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert data["service"].startswith("Smart Manufacturing")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["simulator"] == "running"


def test_machines(client):
    r = client.get("/machines")
    assert r.status_code == 200
    machines = r.json()["machines"]
    assert len(machines) > 0
    m = machines[0]
    for col in ["machine_id", "temperature_c", "failure_probability"]:
        assert col in m


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "oee" in data
    assert "avg_failure_probability" in data
    assert 0.0 <= data["oee"] <= 1.0


def test_predict(client):
    r = client.get("/predict")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] > 0
    assert "failure_probability" in data["predictions"][0]


def test_machine_history(client):
    # pick a real machine
    machines = client.get("/machines").json()["machines"]
    mid = machines[0]["machine_id"]
    r = client.get(f"/machines/{mid}/history?limit=10")
    assert r.status_code == 200
    hist = r.json()["history"]
    assert len(hist) <= 10


def test_unknown_machine_404(client):
    r = client.get("/machines/NOPE")
    assert r.status_code == 404


def test_maintenance_endpoint(client):
    machines = client.get("/machines").json()["machines"]
    mid = machines[0]["machine_id"]
    r = client.post(f"/machines/{mid}/maintenance")
    assert r.status_code == 200
    assert r.json()["status"] == "maintenance_performed"


def test_fault_endpoint(client):
    machines = client.get("/machines").json()["machines"]
    mid = machines[-1]["machine_id"]
    r = client.post(f"/machines/{mid}/fault?fault=bearing_wear")
    assert r.status_code == 200
    assert r.json()["status"] == "fault_injected"


def test_alerts(client):
    r = client.get("/alerts")
    assert r.status_code == 200
    assert "alerts" in r.json()
