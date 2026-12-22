# IronPulse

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

1. Import the same GitHub repository into Vercel and set **Root Directory** to `frontend`.
2. Add the environment variable `VITE_API_BASE_URL` with the Railway backend's public origin, for example `https://your-backend.up.railway.app` (no trailing slash).
3. Deploy or redeploy the frontend. If the Vercel domain changes, update `ML_CORS_ORIGINS` in Railway and redeploy/restart the backend.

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
