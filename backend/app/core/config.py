import os
import re
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = ROOT_DIR.parent
DATA_DIR = Path(os.environ.get("ML_DATA_DIR", str(PROJECT_DIR / "data")))
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOADED_DATA_DIR = Path(
    os.environ.get(
        "ML_UPLOADED_DATA_DIR",
        str(DATA_DIR / "Uploaded files"),
    )
)
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = Path(os.environ.get("ML_ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
MODEL_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = Path(os.environ.get("ML_REPORTS_DIR", str(PROJECT_DIR / "Reports")))
TRAINING_DATA_DIR = DATA_DIR / "training_sets"
DRIFT_FEED_DIR = Path(os.environ.get("ML_DRIFT_FEED_DIR", str(DATA_DIR / "drift_feed")))
DRIFT_POLL_INTERVAL_SECONDS = int(os.environ.get("ML_DRIFT_POLL_INTERVAL_SECONDS", "60"))
SIMULATOR_IDLE_TIMEOUT_SECONDS = int(
    os.environ.get("ML_SIMULATOR_IDLE_TIMEOUT_SECONDS", "900")
)
SIMULATOR_HISTORY_RETENTION_HOURS = float(
    os.environ.get("ML_SIMULATOR_HISTORY_RETENTION_HOURS", "3")
)
SIMULATOR_HISTORY_CLEANUP_INTERVAL_SECONDS = 3 * 60 * 60
SIMULATOR_IDLE_CHECK_SECONDS = 60
if SIMULATOR_IDLE_TIMEOUT_SECONDS < 60:
    raise ValueError("ML_SIMULATOR_IDLE_TIMEOUT_SECONDS cannot be below 60 seconds")
if SIMULATOR_HISTORY_RETENTION_HOURS < 0.25:
    raise ValueError("ML_SIMULATOR_HISTORY_RETENTION_HOURS cannot be below 0.25 hours")
MQTT_ENABLED_VALUE = os.environ.get("ML_MQTT_ENABLED", "true").strip().lower()
if MQTT_ENABLED_VALUE not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
    raise ValueError("ML_MQTT_ENABLED must be a boolean value")
MQTT_ENABLED = MQTT_ENABLED_VALUE in {"1", "true", "yes", "on"}
MQTT_HOST = os.environ.get("ML_MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.environ.get("ML_MQTT_PORT", "1883"))
MQTT_CLIENT_ID = os.environ.get("ML_MQTT_CLIENT_ID") or None
MQTT_QUEUE_SIZE = int(os.environ.get("ML_MQTT_QUEUE_SIZE", "1800"))
MQTT_SHUTDOWN_DRAIN_SECONDS = float(os.environ.get("ML_MQTT_SHUTDOWN_DRAIN_SECONDS", "3"))
MQTT_USERNAME = os.environ.get("ML_MQTT_USERNAME") or None
MQTT_PASSWORD = os.environ.get("ML_MQTT_PASSWORD") or None
if bool(MQTT_USERNAME) != bool(MQTT_PASSWORD):
    raise ValueError("ML_MQTT_USERNAME and ML_MQTT_PASSWORD must be configured together")


def _environment_boolean(name: str, default: str = "false") -> bool:
    value = os.environ.get(name, default).strip().lower()
    if value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
        raise ValueError(f"{name} must be a boolean value")
    return value in {"1", "true", "yes", "on"}


MQTT_TLS_ENABLED = _environment_boolean("ML_MQTT_TLS_ENABLED")
MQTT_TLS_INSECURE = _environment_boolean("ML_MQTT_TLS_INSECURE")
if MQTT_TLS_INSECURE and not MQTT_TLS_ENABLED:
    raise ValueError("ML_MQTT_TLS_INSECURE requires ML_MQTT_TLS_ENABLED")
MQTT_TLS_CA_CERT = os.environ.get("ML_MQTT_TLS_CA_CERT") or None
MQTT_TLS_CLIENT_CERT = os.environ.get("ML_MQTT_TLS_CLIENT_CERT") or None
MQTT_TLS_CLIENT_KEY = os.environ.get("ML_MQTT_TLS_CLIENT_KEY") or None
if bool(MQTT_TLS_CLIENT_CERT) != bool(MQTT_TLS_CLIENT_KEY):
    raise ValueError(
        "ML_MQTT_TLS_CLIENT_CERT and ML_MQTT_TLS_CLIENT_KEY must be configured together"
    )
if (MQTT_TLS_CA_CERT or MQTT_TLS_CLIENT_CERT or MQTT_TLS_CLIENT_KEY) and not MQTT_TLS_ENABLED:
    raise ValueError("MQTT TLS certificate paths require ML_MQTT_TLS_ENABLED")
MQTT_TOPIC_PREFIX = os.environ.get("ML_MQTT_TOPIC_PREFIX", "ironpulse/machines").strip("/")
if re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", MQTT_TOPIC_PREFIX) is None:
    raise ValueError("ML_MQTT_TOPIC_PREFIX must contain literal topic segments only")
MQTT_MACHINE_IDS = tuple(
    dict.fromkeys(
        machine_id.strip()
        for machine_id in os.environ.get("ML_MQTT_MACHINE_IDS", "").split(",")
        if machine_id.strip()
    )
)
_SIMULATOR_MACHINE_IDS = {"MACHINE_001", "MACHINE_002", "MACHINE_003"}
if any(
    re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", machine_id) is None
    or machine_id in _SIMULATOR_MACHINE_IDS
    for machine_id in MQTT_MACHINE_IDS
):
    raise ValueError(
        "ML_MQTT_MACHINE_IDS must contain valid non-simulator machine identifiers"
    )

try:
    SENSOR_FIELD_MAP = json.loads(
        os.environ.get(
            "ML_SENSOR_FIELD_MAP_JSON",
            '{"machine_id":"machine_id","timestamp":"timestamp","sequence_number":"sequence_number","data_source":"data_source","readings":"sensor_data"}',
        )
    )
except json.JSONDecodeError as error:
    raise ValueError("ML_SENSOR_FIELD_MAP_JSON must contain valid JSON") from error
if not isinstance(SENSOR_FIELD_MAP, dict):
    raise ValueError("ML_SENSOR_FIELD_MAP_JSON must contain a JSON object")
for required_key in ("machine_id", "timestamp", "sequence_number", "data_source", "readings"):
    if required_key not in SENSOR_FIELD_MAP or not isinstance(SENSOR_FIELD_MAP[required_key], str):
        raise ValueError(
            "ML_SENSOR_FIELD_MAP_JSON must define string aliases for machine_id, timestamp, "
            "sequence_number, data_source, and readings"
        )
SENSOR_BUFFER_SECONDS = float(os.environ.get("ML_SENSOR_BUFFER_SECONDS", "900"))
SENSOR_ROLLING_WINDOW_READINGS = int(
    os.environ.get("ML_SENSOR_ROLLING_WINDOW_READINGS", "5")
)
if SENSOR_ROLLING_WINDOW_READINGS < 1:
    raise ValueError("ML_SENSOR_ROLLING_WINDOW_READINGS must be positive")
SENSOR_REQUIRED_WINDOW_SECONDS = float(
    os.environ.get("ML_SENSOR_REQUIRED_WINDOW_SECONDS", "0")
)
SENSOR_STALE_AFTER_SECONDS = float(os.environ.get("ML_SENSOR_STALE_AFTER_SECONDS", "30"))
SENSOR_MAX_READINGS_PER_MACHINE = int(
    os.environ.get("ML_SENSOR_MAX_READINGS_PER_MACHINE", "10000")
)
SENSOR_SUMMARY_FLUSH_SECONDS = float(
    os.environ.get("ML_SENSOR_SUMMARY_FLUSH_SECONDS", "2")
)
if SENSOR_SUMMARY_FLUSH_SECONDS <= 0:
    raise ValueError("ML_SENSOR_SUMMARY_FLUSH_SECONDS must be positive")
PREDICTION_INTERVAL_SECONDS = float(
    os.environ.get("ML_PREDICTION_INTERVAL_SECONDS", "5")
)
if not 0.1 <= PREDICTION_INTERVAL_SECONDS <= 3600:
    raise ValueError("ML_PREDICTION_INTERVAL_SECONDS must be between 0.1 and 3600")
_DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "https://ironpulse-five-blush.vercel.app,"
    "https://ironpulse-adil-dev2.vercel.app"
)
_CONFIGURED_CORS_ORIGINS = os.environ.get("ML_CORS_ORIGINS")
CORS_ORIGINS = list(dict.fromkeys(
    [
        origin.strip().rstrip("/")
        for origin in (
            f"{_DEFAULT_CORS_ORIGINS},{_CONFIGURED_CORS_ORIGINS}"
            if _CONFIGURED_CORS_ORIGINS
            else _DEFAULT_CORS_ORIGINS
        ).split(",")
        if origin.strip()
    ]
))

DATABASE_PATH = Path(os.environ.get("ML_DATABASE_PATH", str(DATA_DIR / "ml_platform.db")))
RAILWAY_ENVIRONMENT = bool(
    os.environ.get("RAILWAY_ENVIRONMENT")
    or os.environ.get("RAILWAY_PROJECT_ID")
    or os.environ.get("RAILWAY_SERVICE_ID")
    or str(DATABASE_PATH).startswith("/app/storage/")
)
DATABASE_BACKUP_DIR = Path(
    os.environ.get("ML_DATABASE_BACKUP_DIR", str(DATABASE_PATH.parent / "backups"))
)
LOW_DISK_SPACE_WARNING_BYTES = int(
    os.environ.get("ML_LOW_DISK_SPACE_WARNING_BYTES", str(50 * 1024 * 1024))
)
DIAGNOSTIC_RETENTION_DAYS = int(
    os.environ.get("ML_DIAGNOSTIC_RETENTION_DAYS", "30")
)
if LOW_DISK_SPACE_WARNING_BYTES < 0:
    raise ValueError("ML_LOW_DISK_SPACE_WARNING_BYTES cannot be negative")
if DIAGNOSTIC_RETENTION_DAYS < 1:
    raise ValueError("ML_DIAGNOSTIC_RETENTION_DAYS must be positive")
DEFAULT_DATASET_PATH = DATA_DIR / "Default.csv"
DEFAULT_DATASET_NAME = "default"
