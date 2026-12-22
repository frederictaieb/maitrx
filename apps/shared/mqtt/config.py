import os

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
KEEPALIVE = 60

MQTT_DEVICE_STATUS_TOPIC = "vertige/devices/status"