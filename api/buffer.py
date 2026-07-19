"""In-memory rolling time-series buffer for live telemetry + inference."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional


class TelemetryBuffer:
    """Thread-safe ring buffer of recent telemetry readings per machine."""

    def __init__(self, maxlen_per_machine: int = 300) -> None:
        self._data: Dict[str, Deque[dict]] = {}
        self._lock = threading.Lock()
        self._maxlen = maxlen_per_machine
        self._alerts: Deque[dict] = deque(maxlen=200)
        self._total_samples = 0

    def push(self, reading: dict) -> None:
        with self._lock:
            mid = reading["machine_id"]
            if mid not in self._data:
                self._data[mid] = deque(maxlen=self._maxlen)
            self._data[mid].append(reading)
            self._total_samples += 1
            if reading.get("alert"):
                self._alerts.appendleft(reading)

    def latest(self) -> List[dict]:
        with self._lock:
            return [
                list(buf)[-1] for buf in self._data.values() if buf
            ]

    def history(self, machine_id: str, limit: int = 100) -> List[dict]:
        with self._lock:
            buf = self._data.get(machine_id)
            if not buf:
                return []
            items = list(buf)
            return items[-limit:]

    def all_history(self, limit: int = 100) -> Dict[str, List[dict]]:
        with self._lock:
            return {
                mid: list(buf)[-limit:]
                for mid, buf in self._data.items()
                if buf
            }

    def alerts(self, limit: int = 50) -> List[dict]:
        with self._lock:
            return list(self._alerts)[:limit]

    def stats(self) -> dict:
        with self._lock:
            return {
                "machines": len(self._data),
                "total_samples": self._total_samples,
                "active_alerts": len(self._alerts),
            }
