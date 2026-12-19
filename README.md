# IronPulse

Predictive-maintenance dashboard for failure prediction and remaining-life estimates.

IronPulse combines a React/TypeScript dashboard with a FastAPI and scikit-learn backend. It supports CSV/TXT dataset profiling, failure classification, anomaly detection, sensor forecasting, and asset-grouped remaining useful life (RUL) estimates. Results are advisory and require validation on representative equipment data.

## Requirements

- Python 3.12 (3.11–3.13 supported; 3.14 is not currently supported by the pinned packages)
- Node.js 20+ and npm

## Run locally

From the repository root in PowerShell, install dependencies once:

~~~powershell
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
Set-Location .\frontend
npm install
~~~

Start the backend in a PowerShell terminal:

~~~powershell
Set-Location .\backend
$env:ML_UPLOADED_DATA_DIR = (Join-Path (Resolve-Path ..\data).Path "Uploaded files")
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
~~~

Start the frontend in a second terminal:

~~~powershell
Set-Location .\frontend
npm run dev -- --host 127.0.0.1
~~~

Open http://localhost:5173. API docs are available at http://127.0.0.1:8000/docs. To run the Docker setup instead, use docker compose up --build from the repository root.

## Data and safety

The included data/Default.csv is the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository (DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Optional training datasets, uploaded files, databases, trained model artifacts, and generated reports are intentionally excluded; add local datasets under data/training_sets/.

Model forecasts, failure classifications, and RUL estimates are prototypes, not certified safety guidance. Validate with independent, representative data and domain experts before operational use.
