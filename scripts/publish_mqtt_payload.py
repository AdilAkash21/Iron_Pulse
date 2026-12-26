"""Validate and publish one complete IronPulse telemetry payload over MQTT."""

import argparse
import json
import sys
from pathlib import Path

import paho.mqtt.client as mqtt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.simulator import TelemetryMessage  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, help="JSON payload file; omit to read stdin")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic-prefix", default="ironpulse/machines")
    parser.add_argument("--username")
    parser.add_argument("--password")
    parser.add_argument("--ca-cert")
    parser.add_argument("--client-cert")
    parser.add_argument("--client-key")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--insecure", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        payload = (
            json.loads(args.payload.read_text(encoding="utf-8"))
            if args.payload
            else json.load(sys.stdin)
        )
        message = TelemetryMessage.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Payload validation failed: {error}", file=sys.stderr)
        return 2

    if message.data_source != "mqtt":
        print('Payload data_source must be "mqtt".', file=sys.stderr)
        return 2

    if args.insecure and not args.tls:
        print("--insecure requires --tls.", file=sys.stderr)
        return 2
    if bool(args.client_cert) != bool(args.client_key):
        print("--client-cert and --client-key must be provided together.", file=sys.stderr)
        return 2
    if (args.ca_cert or args.client_cert or args.client_key or args.insecure) and not args.tls:
        print("TLS certificate options require --tls.", file=sys.stderr)
        return 2

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        protocol=mqtt.MQTTv311,
    )
    if bool(args.username) != bool(args.password):
        print("--username and --password must be provided together.", file=sys.stderr)
        return 2
    if args.username:
        client.username_pw_set(args.username, args.password)
    if args.tls:
        client.tls_set(
            ca_certs=args.ca_cert,
            certfile=args.client_cert,
            keyfile=args.client_key,
        )
        if args.insecure:
            client.tls_insecure_set(True)

    try:
        client.connect(args.host, args.port, keepalive=30)
        client.loop_start()
        topic = f"{args.topic_prefix.strip('/')}/{message.machine_id}/telemetry"
        result = client.publish(topic, message.model_dump_json(), qos=1)
        result.wait_for_publish(timeout=5)
        if not result.is_published():
            print("Broker did not acknowledge the MQTT publish.", file=sys.stderr)
            return 3
        print(topic)
        return 0
    except OSError as error:
        print(f"MQTT publish failed: {error}", file=sys.stderr)
        return 3
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
