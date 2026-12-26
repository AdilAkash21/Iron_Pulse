# Implementation Plan: Simplify IronPulse Around Failure Prediction

**Date**: 2026-12-24

## Summary

Simplify IronPulse around its primary purpose: **train, evaluate, and use machine-failure classification models**.

The plan removes operations-only capabilities that are not required for failure prediction, reduces the oversized operations dashboard and backend service monolith, and safely cleans generated models/data. **Live Monitoring is a protected boundary:** its frontend, live APIs, simulator, ingestion, scheduler, health tracking, sensor forecasting, alerts, and persistence are not to be changed or removed.

## Existing Architecture Inspection

- Backend: FastAPI + SQLAlchemy + pandas + scikit-learn.
- Frontend: React/TypeScript SPA with a route switch between the Operations Dashboard and Live Monitoring.
- Core failure-prediction flow:
  - dataset upload/configuration
  - automatic dataset understanding
  - classification training/evaluation
  - failure-risk prediction
  - future failure probability training and live inference
- Live Monitoring uses:
  - simulator and MQTT ingestion
  - sensor processor and rolling history
  - prediction scheduler
  - streaming prediction engine
  - health/degradation tracking
  - sensor forecasting
  - alerts
  - streaming storage/history
- Current complexity:
  - `frontend/src/App.tsx`: 3,543 nonblank lines
  - `frontend/src/App.css`: 3,646 nonblank lines
  - `backend/app/services.py`: 2,283 nonblank lines
  - 27 backend Python modules
  - 132 registered datasets, 44 experiment records, 29 RUL experiments, 27 drift monitors in the inspected local database
  - 157 model artifacts in `backend/artifacts/models`
- Current storage:
  - project: about 1.92 GiB
  - backend artifacts/models: about 1.19 GiB
  - backend virtual environment: about 355 MiB
  - frontend node_modules: about 95 MiB
  - training datasets: about 172 MiB
  - uploaded datasets: about 87 MiB

## Requirements

- **REQ-001**: Preserve Live Monitoring behavior, UI, APIs, simulator, ingestion, scheduler, health tracking, sensor forecasting, alerts, and live persistence.
- **REQ-002**: Retain the failure-prediction workflow: dataset upload, automatic understanding/configuration, classification training, evaluation, prediction, and prediction history.
- **REQ-003**: Retain future failure probability training/inference where verified timestamps and failure events support it.
- **REQ-004**: Keep Remaining Useful Life and machine Health Index visible on the dashboard, with clear model/data-sufficiency status.
- **REQ-005**: Remove drift monitoring from the operations application while preserving live monitoring.
- **REQ-006**: Remove batch anomaly detection and standalone batch sensor forecasting from the operations application.
- **REQ-007**: Remove operations reports, explainability, and model-comparison surfaces that do not directly support failure prediction.
- **REQ-008**: Simplify dataset ingestion to the minimum formats needed for failure-prediction and RUL datasets; keep generic column understanding.
- **REQ-009**: Reduce the backend monolith by extracting core classification, dataset, and RUL responsibilities.
- **REQ-010**: Reduce the frontend operations dashboard complexity while leaving Live Monitoring route and component untouched.
- **REQ-011**: Remove obsolete generated models, datasets, reports, and local dependency directories safely.
- **REQ-012**: Preserve database compatibility and provide backup/recovery before destructive cleanup.
- **REQ-013**: Validate all retained behavior and prove Live Monitoring is unchanged.

## Technical Context

- **Language/Version**: Python 3.11/3.12, TypeScript 7, React 19
- **Primary Dependencies**: FastAPI, SQLAlchemy, pandas, NumPy, scikit-learn, joblib, Vite
- **Storage**: SQLite plus filesystem datasets/model artifacts
- **Testing**: pytest, Node test runner, TypeScript build, oxlint
- **Target Platform**: Windows development, Docker backend, Vercel frontend
- **Primary Constraint**: Live Monitoring must remain behaviorally unchanged
**Simplification Constraint**: Remove only operations-only features; do not create a second prediction engine

## Constitution Check

- **Preserve working behavior**: PASS — Live Monitoring is explicitly protected.
- **Prefer surgical changes**: PASS — remove only proven operations-only surfaces.
- **No duplicate engines**: PASS — classification remains in existing services/pipelines.
- **Data safety**: PASS — backup database and archive user datasets before deletion.
- **No fabricated predictions**: PASS — keep validation gates and unavailable states.
- **Simple architecture**: PASS — extract core responsibilities instead of adding more abstraction.
- **Test before deletion**: PASS — baseline tests and live route checks are required.

## Applied Guidelines

- **Guideline**: project-recon
- **Rules Used**: source sizing, generated-directory exclusion, language LOC breakdown
- **Reference**: project-recon skill
- **Guideline**: creating-implementation-plan
- **Rules Used**: requirement traceability, task breakdown, phase ordering
- **Reference**: creating-implementation-plan skill

## Protected Live Monitoring Boundary

The following files and behavior are **out of scope for modification**:

- `frontend/src/LiveMonitoring.tsx`
- `frontend/src/LiveMonitoringPage.tsx`
- `frontend/src/liveMonitoringUtils.ts`
- `backend/app/simulator.py`
- `backend/app/prediction_engine.py`
- `backend/app/prediction_scheduler.py`
- `backend/app/sensor_processing.py`
- `backend/app/sensor_aggregation.py`
- `backend/app/telemetry_ingestion.py`
- `backend/app/mqtt_service.py`
- `backend/app/streaming_storage.py`
- `backend/app/alert_service.py`
- `backend/app/health_index.py`
- `backend/app/streaming_forecasting.py`
- `backend/app/simulator_training.py`
- `backend/app/failure_forecasting.py`

`backend/app/main.py` may be modified only to remove operations-only route registrations; every live route and lifespan dependency must remain intact.

## Implementation Steps

### Step 1: Establish a protected baseline
- **Requirements**: REQ-001, REQ-011, REQ-012
- **Description**:
  - Record current test results and live route behavior.
  - Save database and active model manifest.
  - Snapshot hashes for protected Live Monitoring files.
  - Create a deletion manifest that lists every file/module/endpoint to remove.

### Step 2: Keep RUL and Health Index, remove drift
- **Requirements**: REQ-004, REQ-005, REQ-012
- **Description**:
  - Retain RUL training, prediction, and dashboard output.
  - Add a clear machine Health Index panel to the operations dashboard.
  - Keep RUL and Health Index outputs separate from failure probability.
  - Show unavailable/insufficient-data status instead of fabricated values.
  - Remove drift configuration/check endpoints and frontend status panel.
  - Remove `backend/app/drift.py` only after no retained route imports it.
  - Keep RUL database columns/tables and compatibility.

### Step 3: Remove operations-only prediction extras
- **Requirements**: REQ-006, REQ-007
- **Description**:
  - Remove batch anomaly detection endpoint/module.
  - Remove standalone batch sensor forecasting endpoint/module.
  - Remove report generation endpoints and report files.
  - Remove explainability and model-comparison endpoints/UI.
  - Preserve live sensor forecasting and live future failure probability.

### Step 4: Simplify dataset upload and configuration
- **Requirements**: REQ-002, REQ-008
- **Description**:
  - Keep CSV upload and generic automatic dataset understanding.
  - Remove ZIP, XLS, XLSX, multi-file relationship scanning, and upload-order assumptions from the operations workflow.
  - Keep machine identifier, timestamp/cycle, failure target, and sensor role mapping.
  - Keep failure-class confirmation and leakage checks.
  - Do not change live telemetry input schema.

### Step 5: Extract core classification responsibilities
- **Requirements**: REQ-002, REQ-004, REQ-009
- **Description**:
  - Split `backend/app/services.py` into focused modules for:
    - dataset registry
    - classification training/evaluation
    - failure-risk prediction
    - preprocessing summary
    - RUL training/prediction
  - Keep existing model artifacts, experiment records, and API response shapes.
  - Remove report/comparison/explainability code from the core service.

### Step 6: Simplify the Operations Dashboard
- **Requirements**: REQ-002, REQ-004, REQ-010
- **Description**:
  - Extract `OperationsDashboard` from `frontend/src/App.tsx`.
  - Split the operations UI into focused components:
    - dataset picker/upload
    - dataset understanding
    - classification training
    - evaluation/prediction
    - future failure probability
    - RUL and Health Index summary
    - recent predictions
  - Keep `App.tsx` as only the route switch.
  - Keep `LiveMonitoringPage` and `LiveMonitoring` unchanged.
  - Remove CSS selectors used only by deleted operations sections; do not move or edit live-monitoring selectors.

### Step 7: Retain only useful model and dataset artifacts
- **Requirements**: REQ-011, REQ-012
- **Description**:
  - Back up the database before cleanup.
  - Keep the latest validated classification model per active dataset.
  - Keep the latest validated future-failure model and active live 30-minute model.
  - Keep the latest validated RUL model and RUL datasets.
  - Delete older failed/rejected experiment artifacts only when no database experiment references them.
  - Archive or delete old uploaded datasets/training sets only after verifying they are not active or referenced.
  - Remove generated `backend/.venv`, `frontend/node_modules`, `frontend/dist`, and old report outputs from local working directories; reinstall from manifests when needed.

### Step 8: Final validation and documentation
- **Requirements**: REQ-001, REQ-002, REQ-003, REQ-004, REQ-013
- **Description**:
  - Run complete backend tests.
  - Run frontend build, tests, and lint.
  - Verify the live route, live API, simulator, prediction scheduler, health history, and 30-minute future forecast.
  - Verify classification training/prediction and future failure probability remain usable.
  - Verify RUL and Health Index are visible and clearly label unavailable/relative estimates.
  - Verify deleted endpoints return 404 or are absent from OpenAPI.
  - Update README and remove obsolete configuration/documentation.

## Project Structure After Simplification

```text
backend/app/
  main.py                  # application composition and retained routes
  database.py
  models.py
  schemas.py
  dataset_registry.py      # extracted core dataset registry
  classification.py        # extracted training/evaluation/prediction
  dataset_understanding.py
  failure_forecasting.py
  services.py              # reduced compatibility facade, if still needed

  # protected Live Monitoring modules
  simulator.py
  prediction_engine.py
  prediction_scheduler.py
  sensor_processing.py
  sensor_aggregation.py
  telemetry_ingestion.py
  mqtt_service.py
  streaming_storage.py
  alert_service.py
  health_index.py
  streaming_forecasting.py
  simulator_training.py

frontend/src/
  App.tsx                  # route switch only
  OperationsDashboard.tsx
  operations/
    DatasetPicker.tsx
    DatasetUnderstanding.tsx
    ClassificationTraining.tsx
    FailurePrediction.tsx
    FutureFailureForecast.tsx
    RulHealthDashboard.tsx
    PredictionHistory.tsx
  LiveMonitoringPage.tsx   # unchanged
  LiveMonitoring.tsx       # unchanged
  liveMonitoringUtils.ts   # unchanged
  App.css                  # live styles retained; unused operations styles removed
```

## Task Breakdown

### Phase 1: Protected Baseline and Safety

- [x] T001 [Plan:1.1] Capture backend test, frontend build/test/lint, live route, and live API baseline results.
- [x] T002 [Plan:1.1] Save a database backup and record current dataset, experiment, model, and drift counts.
- [x] T003 [Plan:1.1] Record SHA-256 hashes for all protected Live Monitoring files.
- [x] T004 [Plan:1.1] Create an exact deletion manifest for operations-only modules, routes, frontend sections, CSS, datasets, and model artifacts.

### Phase 2: Remove Operations-Only Features

- [x] T005 [Plan:2.1] Retain RUL endpoints and RUL model support in `backend/app/main.py`.
- [x] T006 [Plan:2.1] Add concise RUL and Health Index dashboard summaries to `frontend/src/App.tsx`.
- [x] T007 [Plan:2.1] Remove drift configuration/check endpoints and frontend status panel.
- [x] T008 [Plan:2.1] Remove `backend/app/drift.py` after import/reference checks.
- [x] T009 [Plan:2.2] Remove batch anomaly endpoint/module `backend/app/anomaly.py`.
- [x] T010 [Plan:2.2] Remove standalone batch forecasting endpoint/module `backend/app/forecasting.py`.
- [x] T011 [Plan:2.3] Remove report, explainability, and model-comparison endpoints and frontend sections.
- [x] T012 [Plan:2.3] Remove report-only static mounts and obsolete report configuration.

### Phase 3: Simplify Dataset and Classification Flow

- [x] T013 [Plan:3.1] Remove ZIP/XLS/XLSX/multi-file relationship upload behavior from `backend/app/services.py`.
- [x] T014 [Plan:3.1] Simplify upload UI to CSV/TXT in `frontend/src/App.tsx`.
- [x] T015 [Plan:3.1] Keep generic column-role, failure-label, timestamp/cycle, and sensor mapping behavior.
- [ ] T016 [Plan:3.2] Extract dataset registry functions from `backend/app/services.py` into `backend/app/dataset_registry.py`.
- [ ] T017 [Plan:3.2] Extract classification training/evaluation/prediction functions into `backend/app/classification.py`.
- [ ] T018 [Plan:3.2] Reduce `backend/app/services.py` to a compatibility facade or remove it if no imports remain.
- [ ] T019 [Plan:3.2] Update `backend/app/main.py` to import the focused core modules without changing live route registrations.

### Phase 4: Simplify the Operations Frontend

- [ ] T020 [Plan:4.1] Extract `OperationsDashboard` from `frontend/src/App.tsx` into `frontend/src/OperationsDashboard.tsx`.
- [ ] T021 [P] [Plan:4.1] Create `frontend/src/operations/DatasetPicker.tsx`.
- [ ] T022 [P] [Plan:4.1] Create `frontend/src/operations/DatasetUnderstanding.tsx`.
- [ ] T023 [P] [Plan:4.1] Create `frontend/src/operations/ClassificationTraining.tsx`.
- [ ] T024 [P] [Plan:4.1] Create `frontend/src/operations/FailurePrediction.tsx`.
- [ ] T025 [P] [Plan:4.1] Create `frontend/src/operations/FutureFailureForecast.tsx`.
- [ ] T026 [P] [Plan:4.1] Create `frontend/src/operations/RulHealthDashboard.tsx`.
- [ ] T027 [P] [Plan:4.1] Create `frontend/src/operations/PredictionHistory.tsx`.
- [ ] T028 [Plan:4.1] Keep `frontend/src/App.tsx` as only the Live Monitoring/Operations route switch.
- [ ] T029 [Plan:4.1] Remove unused operations-only CSS selectors from `frontend/src/App.css`.

### Phase 5: Safe Storage Cleanup

- [ ] T030 [Plan:5.1] Create a model-retention report: latest validated model per dataset/task plus active live model.
- [ ] T031 [Plan:5.1] Delete/rearchive only model artifacts not referenced by active experiments and not required by live inference.
- [ ] T032 [Plan:5.1] Create a dataset-retention report: active, referenced, official, synthetic, and uploaded datasets.
- [ ] T033 [Plan:5.1] Archive/delete obsolete uploaded/training datasets after database/reference verification.
- [ ] T034 [Plan:5.1] Remove old report outputs and obsolete local generated directories.
- [ ] T035 [Plan:5.1] Remove local `backend/.venv`, `frontend/node_modules`, and `frontend/dist` after validation; restore from manifests only when needed.

### Phase 6: Final Validation

- [ ] T036 [Plan:6.1] Run complete backend pytest suite.
- [ ] T037 [Plan:6.1] Run frontend build, tests, and lint.
- [ ] T038 [Plan:6.1] Verify live route, simulator, live API, scheduler, health history, and 30-minute forecast.
- [ ] T039 [Plan:6.1] Verify classification training, evaluation, prediction, future failure probability, and prediction history.
- [ ] T040 [Plan:6.1] Verify removed endpoints are absent from OpenAPI and return 404.
- [ ] T041 [Plan:6.1] Compare protected Live Monitoring file hashes with the baseline.
- [ ] T042 [Plan:6.1] Update README with the simplified architecture and commands.

## Requirement Mapping

| REQ ID | Description | Plan Items | Implementation Evidence |
|--------|-------------|------------|------------------------|
| REQ-001 | Preserve Live Monitoring unchanged | 1.1, 6.1 | Protected file hash comparison; live route/API test results |
| REQ-002 | Keep failure-prediction workflow | 3.1, 3.2, 4.1 | `dataset_registry.py`, `classification.py`, `ClassificationTraining.tsx`, `FailurePrediction.tsx` |
| REQ-003 | Keep future failure probability | 1.1, 6.1 | `backend/app/failure_forecasting.py`, `FutureFailureForecast.tsx` |
| REQ-004 | Keep RUL and Health Index dashboard outputs | 2.1, 4.1, 6.1 | RUL API/UI and Health Index summary |
| REQ-005 | Remove drift operations extras | 2.1 | Removed drift routes/UI/module |
| REQ-006 | Remove batch anomaly/forecast extras | 2.2 | Removed `anomaly.py`, `forecasting.py` routes |
| REQ-007 | Remove reports/explainability/comparison | 2.3 | Removed endpoints/UI and report static mounts |
| REQ-008 | Simplify dataset ingestion | 3.1 | CSV/TXT upload, generic role mapping |
| REQ-009 | Extract core backend responsibilities | 3.2 | Focused dataset/classification/RUL modules |
| REQ-010 | Simplify operations frontend | 4.1 | Route-only `App.tsx`, focused operations components |
| REQ-011 | Clean generated storage safely | 5.1 | Model/dataset retention reports and cleanup |
| REQ-012 | Preserve database compatibility | 1.1, 2.1, 5.1 | Backup, additive migration, reference checks |
| REQ-013 | Validate retained behavior | 6.1 | Full test/build/lint/live validation results |

## Testing Strategy

- **appType**: mixed SPA + FastAPI
- **Critical user journeys**:
  - upload/configure a binary failure-label dataset
  - train/evaluate a classification model
  - predict failure risk
  - train a supported future failure horizon
  - run Live Monitoring continuously and reconnect dashboard
- **primaryValidationStack**: pytest + TypeScript build + Node tests + oxlint + Docker backend + Vite browser route
- **fallbackMatrix**:
  - backend: Docker backend -> local `.venv` FastAPI test client
  - browser: Playwright -> direct HTTP/DOM route checks
- **Environment requirements**: Python venv, Node/npm, Docker, browser tooling
- **knownGaps**: browser automation may be unavailable; direct HTTP and module checks remain
- **Test data strategy**: use isolated temporary SQLite databases and temporary uploaded files
- **Acceptance criteria**: retained failure-prediction journeys pass, live hashes unchanged, removed endpoints absent, storage is smaller
- **Validation review expectations**: reviewer confirms no Live Monitoring file changed and no live API contract changed
