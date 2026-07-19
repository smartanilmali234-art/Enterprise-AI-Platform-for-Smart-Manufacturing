"""Real-time industrial IoT data simulation package.

This package simulates a fleet of factory machines (CNC, conveyor, press,
robotic arm) emitting live telemetry that a predictive-maintenance model
consumes in real time.
"""
from .iot_simulator import MachineSimulator, FactorySimulator, TelemetryReading

__all__ = ["MachineSimulator", "FactorySimulator", "TelemetryReading"]
