# IronPulse

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for repository layout and source-control boundaries.

A local predictive-maintenance decision-support prototype with a React/TypeScript dashboard and a FastAPI/scikit-learn backend. The platform scans uploaded CSVs, keeps accepted datasets available for later work, and supports classification experiments when a verified binary failure label is present.

## Run locally

This runs the frontend and backend directly on the computer; Docker is not used. Install Python 3.11–3.13 (Python 3.12 recommended), Node.js 20 or newer, and npm first. The pinned backend packages are not currently compatible with Python 3.14. Run the setup commands once from the project root.

### One-time setup

From PowerShell in the project root:

```powershell
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
Set-Location .\frontend
npm install
```

### Start the backend

Open a PowerShell terminal in the project root, then run:

```powershell
Set-Location .\backend
$env:ML_UPLOADED_DATA_DIR = (Join-Path (Resolve-Path ..\data).Path "Uploaded files")
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Start the frontend

Open a second PowerShell terminal in the project root, then run:

```powershell
Set-Location .\frontend
npm run dev -- --host 127.0.0.1
```

Open `http://localhost:5173` for the dashboard. The API documentation is at `http://127.0.0.1:8000/docs`. Stop either service with `Ctrl+C`.

The backend reads the benchmark from `data/Default.csv`, discovers additional CSVs in `data/training_sets/`, and keeps its SQLite database and model artifacts under `backend/data/` and `backend/artifacts/`. Generated reports are saved in the project-root `Reports/` folder by default; set `ML_REPORTS_DIR` to choose another writable destination. The local startup command sets uploaded files to `data/Uploaded files/` inside this project, so uploads do not depend on a fixed user or machine path. For a different writable upload destination, set `ML_UPLOADED_DATA_DIR` before starting the backend.

### Local machine simulator

Start the local-only MQTT broker from the project root before starting the backend:

```powershell
docker compose up -d mosquitto
```

The backend includes an opt-in, in-memory simulator for three machines. It starts stopped and does not persist telemetry, run model predictions, or control real equipment. Readings are labeled `data_source: simulated` and include the AI4I 2020 model inputs (`Type`, air/process temperature in kelvin, rotational speed, torque, and tool wear) alongside simulated sensor measurements. The simulator publishes to `ironpulse/machines/{machine_id}/telemetry`; the ingestion service subscribes to `ironpulse/machines/+/telemetry`. `POST /api/telemetry` accepts the same validated message schema for REST gateways. Check broker and ingestion state with `GET /api/mqtt/status` and `GET /api/ingestion/status`.

Use the simulator routes in the local API at `http://127.0.0.1:8000/docs`: `GET /api/simulator/status`, `POST /api/simulator/start|stop|pause|resume` (optional `machine_id` query parameter; omit it to apply to all machines), `PUT /api/simulator/scenario` with `{"machine_id":"MACHINE_001","scenario":"gradual_deterioration"}`, `POST /api/simulator/abnormal` or `/api/simulator/restore` with `{"machine_id":"MACHINE_001"}`, and `PUT /api/simulator/interval` with `{"interval_seconds":5}`. Available scenarios are `normal`, `gradual_deterioration`, `temperature_rise`, `vibration_rise`, `sudden_change`, `failure`, and `recovery`.

Configure MQTT with `ML_MQTT_ENABLED`, `ML_MQTT_HOST` (default `127.0.0.1`), `ML_MQTT_PORT` (default `1883`), `ML_MQTT_QUEUE_SIZE` (default `1800`), and `ML_MQTT_TOPIC_PREFIX` (default `ironpulse/machines`). Set `ML_MQTT_MACHINE_IDS` to a comma-separated allowlist of real gateway/device IDs, for example `GATEWAY_001,GATEWAY_002`; leave it empty if only the three built-in simulator IDs are used. Broker usernames and passwords must be configured together with `ML_MQTT_USERNAME` and `ML_MQTT_PASSWORD`. TLS can be enabled with `ML_MQTT_TLS_ENABLED=true`; optionally set `ML_MQTT_TLS_CA_CERT`, `ML_MQTT_TLS_CLIENT_CERT`, `ML_MQTT_TLS_CLIENT_KEY`, and only use `ML_MQTT_TLS_INSECURE=true` for controlled troubleshooting. Secrets are read from environment variables and are not returned by status endpoints.

The MQTT bridge subscribes to `{prefix}/+/telemetry` and requires each payload's topic machine ID to match `machine_id`. Payloads must use the same timezone-aware `TelemetryMessage` schema accepted by `POST /api/telemetry`, including `model_features`, `units`, and finite sensor values. Real gateways can map their source fields to this schema, but they must publish the same units and AI4I feature semantics:

| IronPulse field | Required unit/source mapping |
| --- | --- |
| `sensor_values.temperature_c` | Process temperature in °C |
| `sensor_values.air_temperature_c` | Air temperature in °C |
| `sensor_values.vibration_mm_s` | Vibration in mm/s |
| `sensor_values.pressure_bar` | Pressure in bar |
| `sensor_values.rotational_speed_rpm` | Rotational speed in rpm |
| `sensor_values.torque_nm` | Torque in Nm |
| `sensor_values.current_a` | Electrical current in A |
| `sensor_values.power_kw` | Electrical power in kW |
| `sensor_values.load_fraction` | Normalized load fraction |
| `sensor_values.tool_wear_min` | Tool wear in minutes |
| `model_features["Air temperature"]` | Air temperature in kelvin |
| `model_features["Process temperature"]` | Process temperature in kelvin |
| `model_features["Rotational speed"]` | Rotational speed in rpm |
| `model_features["Torque"]` | Torque in Nm |
| `model_features["Tool wear"]` | Tool wear in minutes |

This is an MQTT gateway integration contract, not an OPC-UA/Modbus/PLC driver. It does not claim native protocol support for those systems. PLC, OPC-UA, or Modbus devices need an operator-managed gateway or connector that performs the field mapping and publishes validated MQTT/REST telemetry. Register real IDs explicitly and use broker ACLs, credentials/TLS, least-privilege topics, and network controls appropriate to the deployment.

IronPulse has two ingestion paths:

- `/api/telemetry` accepts only the canonical validated AI4I `TelemetryMessage` and is the only path that can feed canonical ML features.
- `/api/telemetry/raw` preserves heterogeneous payloads in `raw_sensor_readings` without converting, estimating, or treating them as AI4I features.

Raw payloads need envelope fields for `machine_id`, timezone-aware `timestamp`, positive `sequence_number`, `data_source`, and an object of arbitrary channels. The default envelope aliases are `machine_id`, `timestamp`, `sequence_number`, `data_source`, and `sensor_data`. Override them with `ML_SENSOR_FIELD_MAP_JSON`, for example:

```json
{"machine_id":"asset","timestamp":"captured","sequence_number":"seq","data_source":"transport","readings":"channels"}
```

Set the JSON as `ML_SENSOR_FIELD_MAP_JSON` in the backend environment. Raw MQTT payloads are attempted through canonical ingestion first; if they do not match the canonical schema, the configured raw adapter can accept them. Raw ingestion never fabricates canonical sensor fields or makes a prediction available. MQTT or REST raw payloads should include explicit units/quality metadata when available.

### Prepare for live MQTT deployments

The repository includes a live broker override for authenticated TLS MQTT:

1. Create `mqtt/certs/ca.crt`, `mqtt/certs/server.crt`, and `mqtt/certs/server.key`, with the server certificate SAN matching the broker hostname used by gateways.
2. Create `mqtt/password/passwd` using Mosquitto's password tool; include `ironpulse_backend` and gateway/device usernames as needed.
3. Copy `mqtt/live.env.example` to a protected local `.env`, replace the placeholder password, and set real machine IDs.
4. Start with:

```powershell
docker compose --env-file mqtt/live.env.example -f docker-compose.yml -f docker-compose.live.yml up -d
```

The live override expects broker TLS on port 8883. `/api/mqtt/status` reports connection/auth/TLS information, and `/api/mqtt/readiness` reports whether the broker is connected and real MQTT IDs are registered. Readiness warnings do not replace broker ACL, certificate, firewall, clock, calibration, or safety validation.

The default local broker remains anonymous/plaintext for isolated development only. Do not expose it to untrusted networks or physical operations.

To validate one complete payload without implementing another MQTT client, run [scripts/publish_mqtt_payload.py](scripts/publish_mqtt_payload.py) with JSON on stdin or `--payload`:

```powershell
Get-Content gateway-payload.json | python scripts/publish_mqtt_payload.py `
  --host 127.0.0.1 --port 8883 --tls `
  --ca-cert mqtt/certs/ca.crt `
  --username GATEWAY_001 --password "<gateway-secret>"
```

The tool validates the payload with the backend `TelemetryMessage` schema and publishes only if `data_source` is `mqtt`. A gateway user is expected to publish as its machine ID (for example username `GATEWAY_001`) in the supplied ACL pattern.

Set `ML_SIMULATOR_INTERVAL_SECONDS` before backend startup to change the default 5-second sensor interval (allowed range: 0.1–3600 seconds); `ML_SIMULATOR_SEED` selects the deterministic random seed.

Sensor ingestion and machine learning run independently. A lifecycle-managed scheduler evaluates each machine's newest accepted reading every 5 seconds by default; configure the interval with `ML_PREDICTION_INTERVAL_SECONDS`. It reuses only a completed classification model whose validated dataset, artifact, fingerprint, target, and ordered features match AI4I 2020. Check `GET /api/streaming/prediction-capabilities`, `GET /api/streaming/prediction-scheduler`, and `GET /api/streaming/predictions/latest`. When no compatible model exists, the scheduler explicitly reports `unsupported` and returns no probability; anomaly, forecasting, and RUL remain unsupported until compatible streaming models and required history are available. Any model output is advisory and does not control equipment.

Configurable advisory alerts are available at `GET|PUT /api/alerts/config` and `GET /api/alerts`. Alerts can be acknowledged or resolved through `POST /api/alerts/{id}/acknowledge` and `POST /api/alerts/{id}/resolve`, and are deduplicated by active machine/category until resolved. Alert thresholds include compatible model failure probability and optional RUL/sensor limits. Alert, stale-sensor, and prediction-failure events are advisory and must not be interpreted as safety determinations. Diagnostic readings can preserve a pre/post-event window; configure pre/post durations and retention with `ML_DIAGNOSTIC_PRE_EVENT_SECONDS`, `ML_DIAGNOSTIC_POST_EVENT_SECONDS`, and `ML_DIAGNOSTIC_RETENTION_DAYS`. Resolved or expired diagnostic evidence follows the cleanup policy and open/acknowledged alerts are retained until lifecycle resolution.

Raw sensor readings are held in per-machine memory buffers (15 minutes by default), not stored permanently. Configure the buffer with `ML_SENSOR_BUFFER_SECONDS`; `ML_SENSOR_REQUIRED_WINDOW_SECONDS` can increase retention for a model requiring more history, and `ML_SENSOR_MAX_READINGS_PER_MACHINE` sets explicit backpressure capacity. The database remains the source of saved prediction history. Inspect database, buffer, history, and disk usage at `GET /api/storage/status`; create a consistent SQLite snapshot with `POST /api/storage/backup`; download prediction history as CSV from `GET /api/streaming/predictions/export.csv`. Backups default to a `backups` folder beside the configured database and can be relocated with `ML_DATABASE_BACKUP_DIR`. Predictions, datasets, and trained models are never automatically deleted.

For offline restore, stop the backend and run from `backend` in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m app.storage_cli restore --from "C:\path\to\ironpulse-backup.sqlite3" --confirm-restore
```

Restore validates the backup and first creates a safety backup of the current database. The explicit `--confirm-restore` flag is required.

The default benchmark is included. Optional training datasets, uploaded CSVs, drift-feed files, local databases, model artifacts, and generated reports are intentionally excluded from the public source repository; add any optional datasets to `data/training_sets/` locally.

`data/Default.csv` is the synthetic AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository (DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The Docker Compose setup is separate from these local commands. Accepted uploads are written only after scanning succeeds. Existing names are preserved when available; collisions receive a numbered suffix. Rejected files are removed from the temporary staging area and are not registered or kept in the accepted upload directory.

## Deploy to Vercel and Railway

The React frontend can be deployed to Vercel. Deploy the FastAPI backend separately to Railway because it needs a persistent process and disk for its SQLite database, uploaded datasets, trained models, and reports.

### Deploy the backend to Railway

1. Create a Railway project from this GitHub repository. Keep the service root directory at the repository root.
2. Set the service's Dockerfile path to `backend/Dockerfile.railway`.
3. Add a Railway volume mounted at `/app/storage`. This is required to preserve the database, uploads, model artifacts, drift feeds, and reports across redeployments.
4. Add the environment variable `ML_CORS_ORIGINS` with the Vercel site origin, for example `https://your-project.vercel.app`. Separate multiple allowed origins with commas.
5. Generate a public domain for the backend. Verify it by opening `<backend-domain>/api/health`.

### Deploy the frontend to Vercel

1. Import the same GitHub repository into Vercel.
2. The repository root contains `vercel.json`, which builds `frontend` and publishes `frontend/dist`. If Vercel's project settings show a root directory, choose `frontend` and keep `frontend/vercel.json`; otherwise keep repository root and use the root `vercel.json`.
3. Add the environment variable `VITE_API_BASE_URL` with the Railway backend's public origin, for example `https://your-backend.up.railway.app` (no trailing slash).
4. Deploy or redeploy the frontend. If the Vercel domain changes, update `ML_CORS_ORIGINS` in Railway and redeploy/restart the backend.

Do not deploy the repository-root FastAPI backend as the Vercel frontend project. The backend requires a persistent process/disk and is deployed separately to Railway.

The local Vite proxy remains available when `VITE_API_BASE_URL` is unset. The Railway image includes the default benchmark dataset; optional local datasets are not included.

## Dataset scanning and supported capabilities

Upload one or more CSV files through the drop zone beside the active-dataset controls. The backend checks that the file can be read, headers are valid and unique, and the contents have a supported shape. There is no application-level upload-size limit; practical file size is constrained by available disk, memory, and processing time.

- A complete binary label (0/1) with at least four examples of each class is accepted for failure-prediction training.
- Unlabeled CSVs with varying numeric sensor features and at least 20 rows can be accepted as anomaly-detection data.
- A monotonically ordered time field can additionally identify time-series/forecasting data. The project currently profiles such data; it does not run a forecasting model.
- Per-asset time fields and an RUL-like target are marked as RUL candidates; configure and validate an asset-grouped regression model in the RUL workflow before estimates are enabled.
- Unsupported, unreadable, malformed, or fundamentally incompatible files are rejected with a reason. Missing sensor values and duplicate rows are reported in the data profile.

Capability labels describe data suitability, not a guarantee of predictive quality or production readiness. Accepted datasets remain selectable after upload.

## Classification workflow

- Preprocessing is fitted as part of the model pipeline: median/mode imputation, numeric scaling, and categorical one-hot encoding.
- IDs, time keys, failure-mode fields (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), and failure-mode descriptions are excluded from model features to reduce leakage.
- Eight classifier choices are available: logistic regression, decision tree, random forest, extra trees, gradient boosting, K-nearest neighbors, linear SVM, and Gaussian naive Bayes.
- Training uses stratified train, validation, and held-out test splits. Probability calibration is fitted within the training data; the decision threshold is selected on validation data using F2.
- The dashboard reports accuracy, precision, recall, F1/F2, specificity, balanced accuracy, false-negative rate/count, confusion matrix, Brier score, ROC-AUC, and average precision where defined.
- Algorithm comparison ranks models on a validation split and does not use the test split. Evaluating a model on its source dataset uses only its held-out test partition; evaluating on another compatible labeled dataset uses that dataset as an external evaluation set.
- Prediction requires a model trained on the currently selected dataset and an input value for every model feature. Prediction history is retained in SQLite.

## Remaining useful life workflow

RUL regression is a separate task from binary failure classification. It supports CSVs with varied column names: map the asset identifier, ordered time/cycle field, RUL target (or a per-asset failure-time field), and target unit in the Model Laboratory. The mapping is saved with the dataset and model experiment.

- A direct RUL target must be numeric, finite, non-negative, and vary across rows. Alternatively, derive RUL from each row's timestamp and the asset's failure timestamp, or from numeric cycle values when the unit is `cycles`.
- Training requires at least five complete asset histories. Train, validation, and test splits keep assets separate; time values must be strictly increasing within each asset.
- The test-set MAE must beat a median-RUL baseline and include at least two held-out assets before the estimate endpoint is enabled. Otherwise, metrics are retained but no estimates are returned.
- Supported regressors are Random Forest, Extra Trees, and Gradient Boosting. Evaluation reports MAE, RMSE, and R² on held-out assets.
- Prediction accepts one current sensor feature vector with the exact fields used during training. Estimates are advisory, clamped to non-negative values, and returned in the configured target unit.
- Passing this prototype quality gate is not a site-approved error threshold or proof of operational safety. Validate on representative independent assets with domain experts before operational use.
- NASA C-MAPSS `train_FD001.txt` through `train_FD004.txt` are recognized as run-to-failure training sets. Their cycle-based targets are derived per engine as `max(time_in_cycles) - time_in_cycles`. This endpoint-derived mode is restricted to the recognized C-MAPSS training-file structure; partial `test_FD00x` histories are not treated as run-to-failure training data.

## Data drift monitoring

Use **Configure all RUL datasets** in the dashboard to create a reference profile for every registered RUL candidate. Each dataset is its own baseline. The backend checks its local feed folder every minute:

```text
data/drift_feed/<dataset_id>/
```

Place CSV batches with the baseline sensor feature column names in the matching folder. Asset, time, target, and failure-time fields are excluded from the profile. Each content fingerprint is processed once; edit the file contents to trigger another check. The dashboard can also run an immediate check.

Numeric and categorical feature distributions are compared with Population Stability Index (PSI); PSI of 0.2 or greater, or a missing-value-rate shift of at least 0.1, flags a feature. These default thresholds are advisory and require calibration against representative production data. This prototype reads local folders only; it does not connect to a cloud, database, or message-broker feed. Reconfigure after registering additional RUL datasets.

## Monitoring and safety limitations

- RUL remains unavailable until a dataset is mapped, a model is trained, and held-out asset validation passes.
- Risk categories and recommendations are advisory prototype outputs, not certified safety limits or operational instructions.
- The included AI4I benchmark and generated/synthetic datasets are not evidence of performance on a particular plant or machine. Synthetic data is labeled as synthetic and must not be presented as real industrial observations.
- This local prototype does not provide authentication, audit-grade access controls, deployment hardening, or a certified safety system. Validate with representative site data and domain experts before operational use; do not connect it directly to safety-critical controls.

## API highlights

- `POST /api/datasets/upload` — scan, validate, and register a CSV or TXT tabular dataset
- `GET /api/datasets` and `GET /api/overview` — dataset catalogue and active profile
- `POST /api/train` — train and persist a classification experiment
- `POST /api/rul/train` and `POST /api/rul/predict` — train, validate, and use an asset-grouped RUL regression model
- `GET /api/rul/status?dataset_id=...` — report whether validated RUL estimates are enabled
- `POST /api/drift/configure`, `GET /api/drift/status`, and `POST /api/drift/check` — configure all RUL baselines, inspect monitoring, and run a check immediately
- `POST /api/compare?dataset_id=...` — compare classifiers on validation data
- `POST /api/evaluate?experiment_id=...&dataset_id=...` — evaluate on held-out or external data
- `POST /api/predict` — make a dataset-bound prediction and persist its result
- `GET /api/rul/status` and `GET /api/drift/status` — explicit availability status
- `GET /api/experiments` and `GET /api/predictions` — stored experiment and prediction history
- `GET /api/streaming/prediction-capabilities` and `GET /api/streaming/predictions/latest` — live model capability and latest per-machine prediction status
- `GET /api/streaming/prediction-scheduler` and `GET /api/streaming/events/latest` — scheduler health and latest published live updates
- `GET /api/storage/status`, `POST /api/storage/backup`, and `GET /api/streaming/predictions/export.csv` — storage monitoring, database backup, and history export
- `POST /api/report?dataset_id=...` — create a downloadable JSON report
- Successful classification and RUL training runs create a model report in `Reports/model_report_<experiment_id>.json`, served at `/reports/model_report_<experiment_id>.json`; existing reports can be regenerated with `POST /api/experiments/{experiment_id}/report`.
- `GET /api/datasets/{dataset_id}/analysis` — capability assessment and detected mappings
- `POST /api/anomaly/detect?dataset_id=...&contamination=0.05` — Isolation Forest anomaly analysis
- `POST /api/forecast/run?dataset_id=...&sensor_column=...&horizon=10&lag_count=3` — chronological lag-feature forecasting

## Docker deployment

Build and start the complete application with:

```powershell
docker compose up --build
```

Open `http://localhost:5173`. Docker volumes persist SQLite data, uploaded CSVs, trained models, reports, and drift feeds across container restarts.

## Implemented workflow status

- Centralized dataset capability analysis for failure, RUL, anomaly detection, and forecasting.
- Isolation Forest anomaly detection with row, sensor, and machine summaries.
- Lag-feature Random Forest forecasting with chronological holdout evaluation.
- Model, database, uploaded-dataset, report, and drift-feed paths are configurable through environment variables.

Anomaly results indicate unusual observations and are not confirmed failure diagnoses. Forecasts do not imply failure probability. RUL estimates remain fail-closed until an asset-grouped model passes the existing baseline gate.
