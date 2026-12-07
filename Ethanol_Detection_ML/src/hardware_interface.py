"""
Hardware Integration Readiness Module for ESP8266 NodeMCU.

NOTE: Live hardware streaming is NOT currently connected. This module provides
a clean, documented adapter interface so future firmware on the ESP8266 NodeMCU
(streaming MQ-3, pH, DHT11/DHT22 Temperature & Humidity) can feed the saved
ML pipeline via HTTP JSON, MQTT, or local Serial (USB-UART).
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import json


@dataclass
class SensorPacket:
    """Standardized payload expected from an ESP8266 NodeMCU sensor node."""

    apparent_ph: float
    mq3_normalized_index: float
    relative_humidity_pct: float
    temperature_c: float
    device_id: str = "esp8266-node-01"
    timestamp_utc: str = ""

    def to_model_dict(self) -> dict[str, float]:
        """Map hardware sensor packet fields to the ML model's UI_INPUT_FEATURES."""
        return {
            "Apparent_pH_Simulated": float(self.apparent_ph),
            "MQ3_Normalized_Response_Index": float(self.mq3_normalized_index),
            "Relative_Humidity_Percentage": float(self.relative_humidity_pct),
            "Temperature_C": float(self.temperature_c),
        }


def parse_esp8266_json_payload(raw_json: str) -> SensorPacket:
    """
    Parse an incoming HTTP/MQTT JSON message from ESP8266.
    Expected keys: {"ph": ..., "mq3": ..., "humidity": ..., "temperature": ...}
    """
    data: dict[str, Any] = json.loads(raw_json)
    return SensorPacket(
        apparent_ph=float(data["ph"]),
        mq3_normalized_index=float(data["mq3"]),
        relative_humidity_pct=float(data["humidity"]),
        temperature_c=float(data["temperature"]),
        device_id=str(data.get("device_id", "esp8266-node-01")),
        timestamp_utc=str(data.get("timestamp", datetime.now(timezone.utc).isoformat())),
    )


def parse_serial_line(line: str) -> SensorPacket:
    """
    Parse a comma-separated UART line from ESP8266:
    Format: ph,mq3,humidity,temperature
    """
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated values (ph,mq3,humidity,temperature), got {len(parts)}")
    return SensorPacket(
        apparent_ph=float(parts[0]),
        mq3_normalized_index=float(parts[1]),
        relative_humidity_pct=float(parts[2]),
        temperature_c=float(parts[3]),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
