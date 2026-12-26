# Project structure

- `backend/app/` - FastAPI application, streaming/MQTT services, models, and storage logic.
- `backend/tests/` - Backend unit and integration tests.
- `frontend/src/` - React application and live-monitoring UI.
- `data/` - Local datasets and runtime data; optional data is generally environment-specific.
- `mqtt/` - Mosquitto configurations, local live-deployment templates, and secret/certificate setup guidance.
- `scripts/` - Repository maintenance and operational Python utilities.
- `docker-compose.yml` - Standard local development stack.
- `docker-compose.live.yml` - Authenticated TLS MQTT override for live deployments.
- `README.md` - Setup, operation, deployment, MQTT, and restore documentation.

Runtime databases, model artifacts, reports, uploads, MQTT passwords, and certificates should remain outside source control or be protected through repository-ignore/deployment-secret mechanisms. The backend application modules remain intentionally flat in `backend/app/` to preserve the existing import surface; larger package decomposition should be a separate migration with import and test updates.
