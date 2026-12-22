import json
import socket

import paho.mqtt.client as mqtt

from apps.shared.mqtt.config import (
    MQTT_DEVICE_STATUS_TOPIC,
    MQTT_HOST,
    MQTT_PORT,
    KEEPALIVE,
)


class MqttPublisher:
    def __init__(self):
        self.hostname = socket.gethostname()
        self.client = mqtt.Client()

    def connect(self):
        self.client.will_set(
            MQTT_DEVICE_STATUS_TOPIC,
            json.dumps(
                {
                    "hostname": self.hostname,
                    "status": "OFFLINE",
                    "last_action": "UNEXPECTED_DISCONNECT",
                    "message": "Déconnexion inattendue",
                }
            ),
            retain=True,
        )

        self.client.connect(MQTT_HOST, MQTT_PORT, KEEPALIVE)
        self.client.loop_start()

    def publish_json(
        self,
        topic: str,
        payload: dict,
        retain: bool = False,
    ):
        self.client.publish(
            topic,
            json.dumps(payload),
            retain=retain,
        )

    def publish_device_status(
        self,
        status: str,
        message: str | None = None,
        last_action: str | None = None,
        retain: bool = True,
    ):
        payload = {
            "hostname": self.hostname,
            "status": status,
            "message": message,
        }

        if last_action is not None:
            payload["last_action"] = last_action

        self.publish_json(
            MQTT_DEVICE_STATUS_TOPIC,
            payload,
            retain=retain,
        )

    def disconnect(self):
        self.publish_device_status(
            status="OFFLINE",
            last_action="APPLICATION_STOPPED",
            message="Application arrêtée",
        )

        self.client.loop_stop()
        self.client.disconnect()