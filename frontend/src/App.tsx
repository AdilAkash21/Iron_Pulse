import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent } from 'react'
import './App.css'
import LiveMonitoringPage from './LiveMonitoringPage'

const AI4I_MEASUREMENT_UNITS: Record<string, string> = {
  'Air temperature': 'K',
  'Process temperature': 'K',
  'Rotational speed': 'rpm',
  Torque: 'Nm',
  'Tool wear': 'min',
}

type DatasetInfo = {
  id: number
  name: string
  source: string
  row_count: number
  feature_count: number
  target_column: string | null
  task_type: string
  capabilities: string[]
  validation_status: string
  file_size_bytes: number
  split_role: string
  missing_value_count: number
  duplicate_count: number
  columns?: string[]
  rul_schema?: {
    asset_column?: string | null
    time_column?: string | null
    target_column?: string | null
    failure_time_column?: string | null
    target_unit?: string
    target_strategy?: string
  }
}

type RulConfiguration = {
  assetColumn: string
  timeColumn: string
  targetSource: 'target' | 'failure_time' | 'run_to_failure'
  targetColumn: string
  failureTimeColumn: string
  targetUnit: string
}

type UploadOutcome = {
  filename: string
  accepted: boolean
  message: string
  fileSizeBytes?: number
  dataset?: DatasetInfo
}

type ModelMetric = number | number[][]

type Overview = {
  active_dataset: DatasetInfo
  total_records: number
  feature_count: number
  missing_value_count: number
  duplicate_record_count: number
  task_type: string
  capabilities: string[]
  file_size_bytes: number
  validation_status: string
  target_distribution: Record<string, number>
  latest_model: { algorithm?: string; metrics?: Record<string, ModelMetric> } | null
  model_performance: Record<string, ModelMetric>
  recent_activity: Array<{ title: string; detail: string; time: string }>
  recent_predictions: Array<{
    id: number
    predicted_class: number
    failure_probability: number | null
    risk_category?: string | null
    dataset_id: number
    created_at: string
  }>
}

type PreprocessingSummary = {
  dataset_id: number
  dataset_name: string
  feature_columns: string[]
  numeric_summary: Record<string, { min: number | null; max: number | null; mean: number | null; std: number | null }>
  categorical_options: Record<string, string[]>
  missing_values: Record<string, number>
  duplicate_rows: number
  target_distribution: Record<string, number>
  recommended_actions: string[]
}

type ComparisonResult = {
  dataset_id: number
  winner: string | null
  results: Array<{ algorithm: string; metrics: Record<string, number> }>
  available?: boolean
  reason?: string
}

type ExplainabilityResult = {
  dataset_id: number
  algorithm: string
  top_features: Array<{ feature: string; importance: number }>
  feature_importance: Array<{ feature: string; importance: number }>
}

type ReportSummary = {
  report_path: string
  summary: { best_model?: string; top_feature: string; observed_failure_prevalence_percent: number }
  best_model?: string
}

type ModelReportSummary = {
  experiment_id: number
  report_path: string
  summary: {
    dataset_name: string
    algorithm: string
    task_type: string
    status: string
    feature_count: number
  }
}

type Experiment = {
  id: number
  dataset_id: number
  algorithm: string
  task_type: string
  status: string
  created_at: string
  metrics: Record<string, number>
}

type RulStatus = {
  status: string
  available: boolean
  message: string
  reason: string
  dataset_id?: number
  experiment_id?: number
  algorithm?: string
  asset_column?: string | null
  time_column?: string | null
  target_unit?: string
  feature_columns?: string[]
  metrics?: {
    validation_mae: number
    test_mae: number
    test_rmse: number
    baseline_test_mae: number
    quality_gate_passed: boolean
  }
}

type RulTrainingResult = {
  dataset_id: number
  experiment_id: number
  algorithm: string
  status: string
  model_report: ModelReportSummary
  target_column: string | null
  target_unit: string
  feature_columns: string[]
  numeric: string[]
  categorical: string[]
  metrics: {
    validation_mae: number
    test_mae: number
    test_rmse: number
    test_r2: number | null
    baseline_test_mae: number
    test_rows: number
    test_asset_count: number
    quality_gate_passed: boolean
  }
  validation: {
    split_strategy: string
    train_asset_count: number
    validation_asset_count: number
    test_asset_count: number
    quality_gate_passed: boolean
  }
}

type RulPredictionResult = {
  estimate: number
  unit: string
  advisory: boolean
}

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
  || 'https://ironpulse-production-a506cf20.up.railway.app'
)

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`
}

function apiFetch(input: string, init?: RequestInit): Promise<Response> {
  return fetch(apiUrl(input), init)
}

function getMedian(values: number[]): number | null {
  const sorted = values.filter(Number.isFinite).sort((left, right) => left - right)
  if (sorted.length === 0) return null

  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle]
}

const RUL_CYCLES_PER_HOUR = 1

function toRulDisplayValue(value: number, unit: string) {
  if (['cycle', 'cycles'].includes(unit.trim().toLowerCase())) {
    return {
      value: value / RUL_CYCLES_PER_HOUR,
      unit: 'hours',
      convertedFromCycles: true,
    }
  }
  return { value, unit, convertedFromCycles: false }
}

type RulDatasetPredictionResult = {
  experiment_id: number
  training_dataset_id: number
  dataset_id: number
  dataset_name: string
  algorithm: string
  unit: string
  prediction_count: number
  predictions: Array<{
    asset_id: string
    current_time: string | number
    estimate: number
  }>
  advisory: boolean
}

type DriftStatus = {
  status: string
  available: boolean
  message: string
  advisory: boolean
  candidate_count: number
  configured_count: number
  poll_interval_seconds: number
  psi_threshold: number
  missing_rate_threshold: number
  feed_root: string
  datasets: Array<{
    dataset_id: number
    dataset_name: string
    configured: boolean
    feed_directory: string
    last_checked_at: string | null
    last_error: string | null
    latest_batch: {
      file_name: string
      status: string
      error: string | null
      result: {
        drifted: boolean
        drifted_features: string[]
      }
      processed_at: string
    } | null
  }>
}

type Evaluation = {
  experiment_id: number
  dataset_id: number
  algorithm: string
  row_count: number
  metrics: Record<string, number>
}

type MetricBarProps = {
  label: string
  fillPercent: number
  valueLabel: string
  variant?: string
}

function MetricBar({ label, fillPercent, valueLabel, variant = '' }: MetricBarProps) {
  const percent = Number.isFinite(fillPercent) ? Math.min(100, Math.max(0, fillPercent)) : 0

  return (
    <div className={`chart-row ${variant}`} role="listitem">
      <span className="chart-label">{label}</span>
      <div
        className="chart-track"
        role="progressbar"
        aria-label={label}
        aria-valuenow={percent}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuetext={valueLabel}
      >
        <div className="chart-fill" style={{ width: `${percent}%` }} />
      </div>
      <strong>{valueLabel}</strong>
    </div>
  )
}

function RulForecastChart({
  prediction,
  timeColumn,
}: {
  prediction: RulDatasetPredictionResult
  timeColumn: string | null
}) {
  const timeIsCycles = /cycle/i.test(timeColumn ?? '')
  const rows = prediction.predictions
    .map((item) => {
      const estimate = toRulDisplayValue(item.estimate, prediction.unit)
      const currentTime = Number(item.current_time)
      return {
        assetId: item.asset_id,
        currentTime: timeIsCycles ? currentTime / RUL_CYCLES_PER_HOUR : currentTime,
        estimate: estimate.value,
      }
    })
    .filter((item) => Number.isFinite(item.currentTime) && Number.isFinite(item.estimate))
  const xMax = Math.max(1, Math.ceil(Math.max(0, ...rows.map((item) => item.currentTime)) / 4) * 4)
  const yMax = Math.max(1, Math.ceil(Math.max(0, ...rows.map((item) => item.estimate)) / 4) * 4)
  const width = 760
  const height = 400
  const margins = { top: 20, right: 24, bottom: 62, left: 76 }
  const plotWidth = width - margins.left - margins.right
  const plotHeight = height - margins.top - margins.bottom
  const xTicks = Array.from({ length: 5 }, (_, index) => xMax * index / 4)
  const yTicks = Array.from({ length: 5 }, (_, index) => yMax * index / 4)
  const unit = toRulDisplayValue(0, prediction.unit).unit
  const xAxisLabel = timeIsCycles ? 'Latest operating time (hours)' : `Latest ${formatLabel(timeColumn ?? 'time')}`

  if (rows.length === 0) return null

  const lowestForecast = rows.reduce((lowest, item) => item.estimate < lowest.estimate ? item : lowest)
  const highestForecast = rows.reduce((highest, item) => item.estimate > highest.estimate ? item : highest)
  const averageForecast = rows.reduce((total, item) => total + item.estimate, 0) / rows.length

  return (
    <figure className="rul-forecast-chart" aria-labelledby="rul-forecast-chart-title">
      <figcaption className="rul-forecast-chart-heading">
        <strong id="rul-forecast-chart-title">Predicted remaining life by latest operating time</strong>
        <span>{rows.length} assets · One point per asset</span>
      </figcaption>
      <div className="rul-forecast-statistics" role="group" aria-label="Forecast summary statistics">
        <div className="rul-forecast-stat">
          <span>Highest forecast</span>
          <strong>{highestForecast.estimate.toFixed(1)} {unit}</strong>
          <small>Asset {highestForecast.assetId}</small>
        </div>
        <div className="rul-forecast-stat">
          <span>Lowest forecast</span>
          <strong>{lowestForecast.estimate.toFixed(1)} {unit}</strong>
          <small>Asset {lowestForecast.assetId}</small>
        </div>
        <div className="rul-forecast-stat">
          <span>Average forecast</span>
          <strong>{averageForecast.toFixed(1)} {unit}</strong>
          <small>Across {rows.length} assets</small>
        </div>
      </div>
      <div className="rul-forecast-chart-plot">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-labelledby="rul-forecast-chart-title rul-forecast-chart-description"
        >
          <desc id="rul-forecast-chart-description">
            Scatter graph showing each asset's latest operating time against its predicted remaining life in {unit}.
            Points are independent asset forecasts, not a time-series curve.
          </desc>
          {yTicks.map((tick) => {
            const y = margins.top + plotHeight - tick / yMax * plotHeight
            return (
              <g key={`y-${tick}`}>
                <line
                  className="rul-forecast-grid-line"
                  x1={margins.left}
                  x2={width - margins.right}
                  y1={y}
                  y2={y}
                />
                <text className="rul-forecast-tick" x={margins.left - 10} y={y} textAnchor="end" dominantBaseline="middle">
                  {Math.round(tick)}
                </text>
              </g>
            )
          })}
          {xTicks.map((tick) => {
            const x = margins.left + tick / xMax * plotWidth
            return (
              <g key={`x-${tick}`}>
                <line
                  className="rul-forecast-grid-line"
                  x1={x}
                  x2={x}
                  y1={margins.top}
                  y2={height - margins.bottom}
                />
                <text className="rul-forecast-tick" x={x} y={height - margins.bottom + 20} textAnchor="middle">
                  {Math.round(tick)}
                </text>
              </g>
            )
          })}
          <line
            className="rul-forecast-axis-line"
            x1={margins.left}
            x2={margins.left}
            y1={margins.top}
            y2={height - margins.bottom}
          />
          <line
            className="rul-forecast-axis-line"
            x1={margins.left}
            x2={width - margins.right}
            y1={height - margins.bottom}
            y2={height - margins.bottom}
          />
          {rows.map((item) => {
            const x = margins.left + item.currentTime / xMax * plotWidth
            const y = margins.top + plotHeight - item.estimate / yMax * plotHeight
            return (
              <circle
                key={`${item.assetId}-${item.currentTime}`}
                className="rul-forecast-point"
                cx={x}
                cy={y}
                r="3.5"
              >
                <title>
                  Asset {item.assetId}: {item.currentTime.toFixed(1)} {timeIsCycles ? 'hours' : 'time units'} elapsed,
                  {` ${item.estimate.toFixed(1)} ${unit} remaining`}
                </title>
              </circle>
            )
          })}
          <text className="rul-forecast-axis-label" x={margins.left + plotWidth / 2} y={height - 12} textAnchor="middle">
            {xAxisLabel}
          </text>
          <text
            className="rul-forecast-axis-label"
            transform={`translate(18 ${margins.top + plotHeight / 2}) rotate(-90)`}
            textAnchor="middle"
          >
            Predicted remaining life ({unit})
          </text>
        </svg>
      </div>
    </figure>
  )
}

function formatLabel(value: string) {
  const acronyms: Record<string, string> = { auc: 'AUC', f1: 'F1', knn: 'KNN', roc: 'ROC', svm: 'SVM' }
  return value
    .split('_')
    .map((part) => acronyms[part.toLowerCase()] ?? part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

function getDefaultDatasetId(datasets: DatasetInfo[]): number | null {
  const defaultDataset = datasets.find((dataset) => (
    dataset.source === 'official'
    && dataset.name.trim().replace(/\.csv$/i, '').toLowerCase() === 'default'
  ))
  return defaultDataset?.id ?? null
}

function getVisibleDatasets(
  datasets: DatasetInfo[],
  showOnlyUploaded: boolean,
  latestUploadDatasetIds: number[] | null,
): DatasetInfo[] {
  if (!showOnlyUploaded) return datasets

  const defaultDatasetId = getDefaultDatasetId(datasets)
  const latestIds = latestUploadDatasetIds?.length ? new Set(latestUploadDatasetIds) : null
  return datasets.filter((dataset) => (
    dataset.id === defaultDatasetId
    || (latestIds ? latestIds.has(dataset.id) : dataset.source === 'uploaded')
  ))
}

function getInitialDatasetId(datasets: DatasetInfo[]): number | null {
  return getDefaultDatasetId(datasets) ?? datasets[0]?.id ?? null
}

function findDatasetColumn(columns: string[], candidates: string[]): string {
  const normalize = (value: string) => value.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
  const normalizedCandidates = candidates.map(normalize)
  return columns.find((column) => normalizedCandidates.includes(normalize(column))) ?? ''
}

function inferRulUnit(column: string): string {
  const normalized = column.toLowerCase().replace(/[^a-z0-9]+/g, '_')
  return ['seconds', 'minutes', 'hours', 'days', 'cycles']
    .find((unit) => normalized.endsWith(`_${unit}`)) ?? 'hours'
}

function getDefaultRulConfiguration(dataset?: DatasetInfo): RulConfiguration {
  const schema = dataset?.rul_schema ?? {}
  const columns = dataset?.columns ?? []
  const targetColumn = schema.target_column
    ?? dataset?.target_column
    ?? findDatasetColumn(columns, [
      'rul',
      'rul_hours',
      'rul_cycles',
      'remaining_useful_life',
      'remaining_life_hours',
      'remaining_life_cycles',
    ])
  const failureTimeColumn = schema.failure_time_column
    ?? findDatasetColumn(columns, ['failure_timestamp', 'failure_timestamp_utc', 'failure_date', 'end_of_life'])

  return {
    assetColumn: schema.asset_column ?? findDatasetColumn(columns, [
      'asset',
      'asset_id',
      'machine',
      'machine_id',
      'unit_id',
      'engine_id',
      'unit_number',
    ]),
    timeColumn: schema.time_column ?? findDatasetColumn(columns, [
      'timestamp',
      'timestamp_utc',
      'datetime',
      'date',
      'time',
      'cycle',
      'cycle_id',
      'cycle_index',
      'operating_cycle',
      'time_in_cycles',
    ]),
    targetSource: schema.target_strategy === 'run_to_failure_endpoints'
      ? 'run_to_failure'
      : targetColumn ? 'target' : failureTimeColumn ? 'failure_time' : 'target',
    targetColumn,
    failureTimeColumn,
    targetUnit: schema.target_unit ?? inferRulUnit(targetColumn),
  }
}

async function fetchJson<T>(input: string): Promise<T> {
  const response = await apiFetch(input)
  const contentType = response.headers.get('content-type') ?? ''
  const text = await response.text()
  if (!contentType.includes('application/json')) {
    throw new Error(
      response.status === 404
        ? 'API configuration is missing. Set VITE_API_BASE_URL to the deployed backend origin.'
        : `API returned ${response.status} ${response.statusText || ''} instead of JSON.`,
    )
  }
  let body: T & { detail?: string }
  try {
    body = JSON.parse(text) as T & { detail?: string }
  } catch {
    throw new Error(`API returned invalid JSON (HTTP ${response.status}).`)
  }
  if (!response.ok) {
    throw new Error(body.detail ?? `Request failed: ${response.status}`)
  }
  if (body.detail) {
    throw new Error(body.detail)
  }
  return body as T
}

function OperationsDashboard() {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [showOnlyUploadedDatasets, setShowOnlyUploadedDatasets] = useState(
    () => window.localStorage.getItem('ml-platform-show-uploads-only') === 'true',
  )
  const [latestUploadDatasetIds, setLatestUploadDatasetIds] = useState<number[] | null>(() => {
    const storedIds = window.localStorage.getItem('ml-platform-latest-upload-ids')
    if (!storedIds) return null
    try {
      const parsed: unknown = JSON.parse(storedIds)
      return Array.isArray(parsed) && parsed.every((id) => Number.isInteger(id) && id > 0)
        ? parsed as number[]
        : null
    } catch {
      return null
    }
  })
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null)
  const [datasetPickerOpen, setDatasetPickerOpen] = useState(false)
  const [activeDatasetOptionIndex, setActiveDatasetOptionIndex] = useState(0)
  const datasetPickerRef = useRef<HTMLDivElement>(null)
  const datasetPickerTriggerRef = useRef<HTMLButtonElement>(null)
  const datasetPickerListRef = useRef<HTMLDivElement>(null)
  const datasetOptionRefs = useRef<Array<HTMLDivElement | null>>([])
  const [preprocessing, setPreprocessing] = useState<PreprocessingSummary | null>(null)
  const [comparison, setComparison] = useState<ComparisonResult | null>(null)
  const [explainability, setExplainability] = useState<ExplainabilityResult | null>(null)
  const [report, setReport] = useState<ReportSummary | null>(null)
  const [isGeneratingReport, setIsGeneratingReport] = useState(false)
  const [reportError, setReportError] = useState<string | null>(null)
  const [modelReport, setModelReport] = useState<ModelReportSummary | null>(null)
  const [isGeneratingModelReport, setIsGeneratingModelReport] = useState(false)
  const [modelReportError, setModelReportError] = useState<string | null>(null)
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [selectedExperimentId, setSelectedExperimentId] = useState<number | null>(null)
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [predictions, setPredictions] = useState<Overview['recent_predictions']>([])
  const [rulStatus, setRulStatus] = useState<RulStatus | null>(null)
  const [rulTraining, setRulTraining] = useState(false)
  const [rulTrainingError, setRulTrainingError] = useState<string | null>(null)
  const [rulTrainingResult, setRulTrainingResult] = useState<RulTrainingResult | null>(null)
  const [rulPredicting, setRulPredicting] = useState(false)
  const [rulPredictionError, setRulPredictionError] = useState<string | null>(null)
  const [rulPredictionResult, setRulPredictionResult] = useState<RulPredictionResult | null>(null)
  const [rulFeatureValues, setRulFeatureValues] = useState<Record<string, string>>({})
  const [rulPredictionDatasetId, setRulPredictionDatasetId] = useState<number | null>(null)
  const [rulDatasetPrediction, setRulDatasetPrediction] = useState<RulDatasetPredictionResult | null>(null)
  const [rulDatasetPredictionError, setRulDatasetPredictionError] = useState<string | null>(null)
  const [rulDatasetPredicting, setRulDatasetPredicting] = useState(false)
  const [rulConfigurations, setRulConfigurations] = useState<Record<number, Partial<RulConfiguration>>>({})
  const [rulAlgorithm, setRulAlgorithm] = useState('random_forest_regressor')
  const [driftStatus, setDriftStatus] = useState<DriftStatus | null>(null)
  const [driftActionBusy, setDriftActionBusy] = useState(false)
  const [driftActionError, setDriftActionError] = useState<string | null>(null)
  const [driftActionMessage, setDriftActionMessage] = useState<string | null>(null)
  const [selectedAlgorithm, setSelectedAlgorithm] = useState('logistic_regression')
  const [activeSection, setActiveSection] = useState('overview')
  const [trainingStatus, setTrainingStatus] = useState('Ready for a new run.')
  const [prediction, setPrediction] = useState<Record<string, string | number>>({})
  const [predictionResult, setPredictionResult] = useState<Record<string, unknown> | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadDropActive, setUploadDropActive] = useState(false)
  const [uploadDialog, setUploadDialog] = useState<{
    phase: 'scanning' | 'results'
    files: File[]
    results?: UploadOutcome[]
  } | null>(null)

  const datasetQuery = selectedDatasetId ? `?dataset_id=${selectedDatasetId}` : ''

  const loadOverview = useCallback(async () => {
    const data = await fetchJson<Overview>(`/api/overview${datasetQuery}`)
    setOverview(data)
  }, [datasetQuery])

  const loadPreprocessing = useCallback(async () => {
    const data = await fetchJson<PreprocessingSummary>(`/api/preprocessing${datasetQuery}`)
    setPreprocessing(data)
  }, [datasetQuery])

  const loadComparison = useCallback(async () => {
    const response = await apiFetch(`/api/compare${datasetQuery}`, { method: 'POST' })
    if (!response.ok) throw new Error(`Comparison failed: ${response.status}`)
    const data = (await response.json()) as ComparisonResult
    setComparison(data)
  }, [datasetQuery])

  const loadExplainability = useCallback(async () => {
    const data = await fetchJson<ExplainabilityResult>(`/api/explainability${datasetQuery}`)
    setExplainability(data)
  }, [datasetQuery])

  const loadSafetyStatus = useCallback(async () => {
    const [rul, drift] = await Promise.all([
      fetchJson<RulStatus>(`/api/rul/status${datasetQuery}`),
      fetchJson<DriftStatus>('/api/drift/status'),
    ])
    setRulStatus(rul)
    setDriftStatus(drift)
  }, [datasetQuery])

  const generateReport = useCallback(async () => {
    setIsGeneratingReport(true)
    setReportError(null)
    setReport(null)
    try {
      const response = await apiFetch(`/api/report${datasetQuery}`, { method: 'POST' })
      if (!response.ok) throw new Error(`Report generation failed: ${response.status}`)
      const data = (await response.json()) as ReportSummary
      setReport(data)
    } catch (error) {
      setReportError(error instanceof Error ? error.message : 'Report generation failed.')
    } finally {
      setIsGeneratingReport(false)
    }
  }, [datasetQuery])

  const generateModelReport = useCallback(async () => {
    if (selectedDatasetId === null) return
    const latestExperiment = experiments
      .filter((experiment) => experiment.dataset_id === selectedDatasetId
        && !['failed', 'invalidated_target_leakage'].includes(experiment.status))
      .sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at))[0]
    if (!latestExperiment) {
      setModelReportError('Train a model on this dataset before generating a model report.')
      return
    }

    setIsGeneratingModelReport(true)
    setModelReportError(null)
    try {
      const response = await apiFetch(`/api/experiments/${latestExperiment.id}/report`, { method: 'POST' })
      const result = await response.json() as ModelReportSummary & { detail?: string }
      if (!response.ok) throw new Error(result.detail ?? `Model report generation failed: ${response.status}`)
      setModelReport(result)
    } catch (error) {
      setModelReportError(error instanceof Error ? error.message : 'Model report generation failed.')
    } finally {
      setIsGeneratingModelReport(false)
    }
  }, [experiments, selectedDatasetId])

  useEffect(() => {
    let cancelled = false
    Promise.all([
      fetchJson<DatasetInfo[]>('/api/datasets'),
      fetchJson<Experiment[]>('/api/experiments'),
      fetchJson<Overview['recent_predictions']>('/api/predictions'),
    ])
      .then(([availableDatasets, history, recentPredictions]) => {
        if (cancelled) return
        const visibleDatasets = getVisibleDatasets(
          availableDatasets,
          showOnlyUploadedDatasets,
          latestUploadDatasetIds,
        )
        setDatasets(visibleDatasets)
        const initialDatasetId = getInitialDatasetId(visibleDatasets)
        setSelectedDatasetId(initialDatasetId)
        setExperiments(history)
        setSelectedExperimentId(
          history.find((experiment) => experiment.dataset_id === initialDatasetId
            && experiment.status !== 'invalidated_target_leakage')?.id ?? null,
        )
        setPredictions(recentPredictions)
      })
      .catch(() => {
        if (!cancelled) setTrainingStatus('Could not load dashboard data.')
      })
    return () => {
      cancelled = true
    }
  }, [showOnlyUploadedDatasets, latestUploadDatasetIds])

  useEffect(() => {
    if (selectedDatasetId === null) return
    const refreshDataset = async () => {
      try {
        await Promise.all([loadOverview(), loadPreprocessing(), loadExplainability(), loadSafetyStatus()])
      } catch (error) {
        setTrainingStatus(error instanceof Error ? error.message : 'Could not load selected dataset.')
      }
    }
    void refreshDataset()
  }, [selectedDatasetId, loadOverview, loadPreprocessing, loadExplainability, loadSafetyStatus])

  useEffect(() => {
    if (!datasetPickerOpen) return

    const closeOnOutsideClick = (event: PointerEvent) => {
      if (event.target instanceof Node && !datasetPickerRef.current?.contains(event.target)) {
        setDatasetPickerOpen(false)
      }
    }
    document.addEventListener('pointerdown', closeOnOutsideClick)
    datasetPickerListRef.current?.focus()
    datasetOptionRefs.current[activeDatasetOptionIndex]?.scrollIntoView({ block: 'nearest' })

    return () => document.removeEventListener('pointerdown', closeOnOutsideClick)
  }, [datasetPickerOpen, activeDatasetOptionIndex])

  const openDatasetPicker = () => {
    const selectedIndex = datasets.findIndex((dataset) => dataset.id === selectedDatasetId)
    setActiveDatasetOptionIndex(Math.max(0, selectedIndex))
    setDatasetPickerOpen(true)
  }

  const selectDatasetFromPicker = (datasetId: number) => {
    handleSelectDataset(datasetId)
    setDatasetPickerOpen(false)
    datasetPickerTriggerRef.current?.focus()
  }

  const handleDatasetPickerKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.preventDefault()
      setDatasetPickerOpen(false)
      datasetPickerTriggerRef.current?.focus()
      return
    }

    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      const dataset = datasets[activeDatasetOptionIndex]
      if (dataset) selectDatasetFromPicker(dataset.id)
      return
    }

    let nextIndex: number | null = null
    if (event.key === 'ArrowDown') nextIndex = Math.min(activeDatasetOptionIndex + 1, datasets.length - 1)
    if (event.key === 'ArrowUp') nextIndex = Math.max(activeDatasetOptionIndex - 1, 0)
    if (event.key === 'Home') nextIndex = 0
    if (event.key === 'End') nextIndex = datasets.length - 1

    if (nextIndex !== null) {
      event.preventDefault()
      setActiveDatasetOptionIndex(nextIndex)
    }
  }

  const handleSelectDataset = (datasetId: number) => {
    setSelectedDatasetId(datasetId)
    setPrediction({})
    setSelectedExperimentId(
      experiments.find((experiment) => experiment.dataset_id === datasetId
        && experiment.status !== 'invalidated_target_leakage')?.id ?? null,
    )
    setPredictionResult(null)
    setComparison(null)
    setReport(null)
    setModelReport(null)
    setModelReportError(null)
    setEvaluation(null)
    setRulTrainingResult(null)
    setRulFeatureValues({})
    setRulPredictionResult(null)
    setRulTrainingError(null)
    setRulPredictionError(null)
    setRulPredictionDatasetId(null)
    setRulDatasetPrediction(null)
    setRulDatasetPredictionError(null)
  }

  const handleEjectDataset = () => {
    const defaultDatasetId = getDefaultDatasetId(datasets)
    if (defaultDatasetId === null) {
      setTrainingStatus('Cannot eject the active dataset because Default.csv is unavailable.')
      return
    }
    if (selectedDatasetId === defaultDatasetId) return

    handleSelectDataset(defaultDatasetId)
    setTrainingStatus('Returned to Default.csv. Other datasets remain saved and selectable.')
  }

  const handleUploadFiles = async (files: File[]) => {
    if (!files.length || uploading) return
    const filesToProcess = files.filter((file) => !/\.(doc|docx|pdf|ppt|pptx)$/i.test(file.name))
    if (!filesToProcess.length) return
    setUploading(true)
    setUploadDialog({ phase: 'scanning', files: filesToProcess })
    try {
      const results: UploadOutcome[] = []
      for (const file of filesToProcess) {
        if (!/\.(csv|txt|zip)$/i.test(file.name)) {
          results.push({
            filename: file.name,
            accepted: false,
            message: 'Only CSV and TXT files are supported.',
          })
          continue
        }

        const formData = new FormData()
        formData.append('file', file)
        try {
          const response = await apiFetch('/api/datasets/upload', {
            method: 'POST',
            body: formData,
          })
          const body = await response.json()
          if (!response.ok) {
            throw new Error(typeof body.detail === 'string' ? body.detail : `Upload failed (${response.status}).`)
          }
          if (body.archive && Array.isArray(body.datasets)) {
            for (const dataset of body.datasets as DatasetInfo[]) {
              results.push({
                filename: dataset.name,
                accepted: true,
                message: [
                  `${Number(dataset.row_count ?? 0).toLocaleString()} rows`,
                  `${dataset.task_type ?? 'dataset'} analysis`,
                  ...(Array.isArray(dataset.capabilities) ? dataset.capabilities.map((item: string) => item.replace(/_/g, ' ')) : []),
                  `validation ${dataset.validation_status ?? 'complete'}`,
                ].join(' · '),
                fileSizeBytes: Number(dataset.file_size_bytes ?? 0),
                dataset,
              })
            }
            for (const rejected of body.rejected ?? []) {
              results.push({
                filename: rejected.name,
                accepted: false,
                message: rejected.message,
              })
            }
          } else {
            results.push({
              filename: file.name,
              accepted: true,
              message: [
                `${Number(body.row_count ?? 0).toLocaleString()} rows`,
                `${body.task_type ?? 'dataset'} analysis`,
                ...(Array.isArray(body.capabilities) ? body.capabilities.map((item: string) => item.replace(/_/g, ' ')) : []),
                ...(Array.isArray(body.validation_notes) ? body.validation_notes : []),
                `validation ${body.validation_status ?? 'complete'}`,
              ].join(' · '),
              fileSizeBytes: Number(body.file_size_bytes ?? file.size),
              dataset: body as DatasetInfo,
            })
          }
        } catch (error) {
          results.push({
            filename: file.name,
            accepted: false,
            message: error instanceof Error ? error.message : 'Upload failed.',
          })
        }
      }
      setUploadDialog({ phase: 'results', files, results })
      const accepted = results.filter((result) => result.accepted && result.dataset)
      if (accepted.length) {
        const lastAccepted = accepted[accepted.length - 1].dataset
        if (lastAccepted) {
          setShowOnlyUploadedDatasets(true)
          window.localStorage.setItem('ml-platform-show-uploads-only', 'true')
          const latestIds = accepted.flatMap((result) => result.dataset ? [result.dataset.id] : [])
          setLatestUploadDatasetIds(latestIds)
          window.localStorage.setItem('ml-platform-latest-upload-ids', JSON.stringify(latestIds))
          const availableDatasets = await fetchJson<DatasetInfo[]>('/api/datasets')
          setDatasets(getVisibleDatasets(availableDatasets, true, latestIds))
          handleSelectDataset(lastAccepted.id)
          setTrainingStatus(`Validated and activated ${lastAccepted.name}.`)
        }
      } else {
        setTrainingStatus('No files passed upload validation. Check the rejection details.')
      }
    } finally {
      setUploading(false)
    }
  }

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    void handleUploadFiles(Array.from(event.target.files ?? []))
    event.target.value = ''
  }

  const collectDroppedFiles = async (items: DataTransferItemList): Promise<File[]> => {
    type DroppedEntry = {
      isFile: boolean
      isDirectory: boolean
      file: (success: (file: File) => void, failure?: (error: DOMException) => void) => void
      createReader: () => {
        readEntries: (
          success: (entries: DroppedEntry[]) => void,
          failure?: (error: DOMException) => void,
        ) => void
      }
    }

    const readEntry = (entry: DroppedEntry): Promise<File[]> => {
      if (entry.isFile) {
        return new Promise((resolve) => {
          entry.file((file) => resolve([file]), () => resolve([]))
        })
      }
      if (!entry.isDirectory) return Promise.resolve([])

      return new Promise((resolve) => {
        const reader = entry.createReader()
        const files: File[] = []
        const readBatch = () => {
          reader.readEntries(
            async (entries) => {
              if (!entries.length) {
                resolve(files)
                return
              }
              for (const child of entries) {
                files.push(...await readEntry(child))
              }
              readBatch()
            },
            () => resolve(files),
          )
        }
        readBatch()
      })
    }

    const files: File[] = []
    for (const item of Array.from(items)) {
      if (item.kind !== 'file') continue
      const entry = item.webkitGetAsEntry?.() as unknown as DroppedEntry | null
      if (entry) {
        files.push(...await readEntry(entry))
      } else if (item.getAsFile()) {
        files.push(item.getAsFile() as File)
      }
    }
    return files
  }

  const handleUploadDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setUploadDropActive(false)
    void collectDroppedFiles(event.dataTransfer.items).then(handleUploadFiles)
  }

  const handleTrain = async () => {
    setTrainingStatus('Training model in progress...')
    setModelReport(null)
    setModelReportError(null)
    try {
      const response = await apiFetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_id: selectedDatasetId, algorithm: selectedAlgorithm }),
      })
      const result = await response.json() as {
        detail?: string
        algorithm: string
        experiment_id: number
        model_report: ModelReportSummary
      }
      if (!response.ok) {
        throw new Error(result.detail || 'Training failed')
      }
      setTrainingStatus(`Training complete with ${result.algorithm}.`)
      setModelReport(result.model_report)
      setSelectedExperimentId(result.experiment_id)
      setComparison(null)
      setReport(null)
      await Promise.all([loadOverview(), loadExplainability()])
      const [history, recentPredictions] = await Promise.all([
        fetchJson<Experiment[]>('/api/experiments'),
        fetchJson<Overview['recent_predictions']>('/api/predictions'),
      ])
      setExperiments(history)
      setPredictions(recentPredictions)
    } catch (error) {
      setTrainingStatus(error instanceof Error ? error.message : 'Training failed.')
    }
  }

  const handleTrainRul = async () => {
    if (selectedDatasetId === null) return
    setRulTraining(true)
    setRulTrainingError(null)
    setRulTrainingResult(null)
    setRulPredictionResult(null)
    setRulDatasetPrediction(null)
    setRulDatasetPredictionError(null)
    setModelReport(null)
    setModelReportError(null)
    try {
      const schema = {
        dataset_id: selectedDatasetId,
        asset_column: rulConfiguration.assetColumn,
        time_column: rulConfiguration.timeColumn,
        target_unit: rulConfiguration.targetUnit,
        algorithm: rulAlgorithm,
        test_size: 0.25,
        ...(rulConfiguration.targetSource === 'target'
          ? { target_column: rulConfiguration.targetColumn }
          : rulConfiguration.targetSource === 'failure_time'
            ? { failure_time_column: rulConfiguration.failureTimeColumn }
            : { derive_from_run_to_failure: true }),
      }
      const response = await apiFetch('/api/rul/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(schema),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'RUL training failed.')

      const trained = result as RulTrainingResult
      setRulTrainingResult(trained)
      setModelReport(trained.model_report)
      setRulFeatureValues(Object.fromEntries(trained.feature_columns.map((column) => [column, ''])))
      setDatasets((current) => current.map((dataset) => dataset.id === selectedDatasetId
        ? {
          ...dataset,
          task_type: 'rul_candidate',
          target_column: trained.target_column,
          capabilities: ['rul_data_candidate'],
          rul_schema: {
            asset_column: rulConfiguration.assetColumn,
            time_column: rulConfiguration.timeColumn,
            target_column: rulConfiguration.targetSource === 'target' ? rulConfiguration.targetColumn : null,
            failure_time_column: rulConfiguration.targetSource === 'failure_time' ? rulConfiguration.failureTimeColumn : null,
            target_unit: rulConfiguration.targetUnit,
            target_strategy: rulConfiguration.targetSource === 'run_to_failure'
              ? 'run_to_failure_endpoints'
              : 'provided_label',
          },
        }
        : dataset))
      setRulStatus(await fetchJson<RulStatus>(`/api/rul/status?dataset_id=${selectedDatasetId}`))
      setExperiments(await fetchJson<Experiment[]>('/api/experiments'))
    } catch (error) {
      setRulTrainingError(error instanceof Error ? error.message : 'RUL training failed.')
    } finally {
      setRulTraining(false)
    }
  }

  const handlePredictRul = async () => {
    if (!rulTrainingResult || selectedDatasetId === null) return
    setRulPredicting(true)
    setRulPredictionError(null)
    setRulPredictionResult(null)
    try {
      const numericFeatures = new Set(rulTrainingResult.numeric)
      const featureValues = Object.fromEntries(
        rulTrainingResult.feature_columns.map((column) => [
          column,
          numericFeatures.has(column) ? Number(rulFeatureValues[column]) : rulFeatureValues[column],
        ]),
      )
      const response = await apiFetch('/api/rul/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: selectedDatasetId,
          experiment_id: rulTrainingResult.experiment_id,
          feature_values: featureValues,
        }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'RUL prediction failed.')
      setRulPredictionResult(result as RulPredictionResult)
    } catch (error) {
      setRulPredictionError(error instanceof Error ? error.message : 'RUL prediction failed.')
    } finally {
      setRulPredicting(false)
    }
  }

  const handlePredictRulDataset = async (datasetId: number) => {
    if (!rulStatus?.experiment_id) return
    setRulDatasetPredicting(true)
    setRulDatasetPredictionError(null)
    setRulDatasetPrediction(null)
    try {
      const response = await apiFetch('/api/rul/predict/dataset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          experiment_id: rulStatus.experiment_id,
        }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Future RUL prediction failed.')
      setRulDatasetPrediction(result as RulDatasetPredictionResult)
    } catch (error) {
      setRulDatasetPredictionError(error instanceof Error ? error.message : 'Future RUL prediction failed.')
    } finally {
      setRulDatasetPredicting(false)
    }
  }

  const handleConfigureDrift = async () => {
    setDriftActionBusy(true)
    setDriftActionError(null)
    setDriftActionMessage(null)
    try {
      const response = await apiFetch('/api/drift/configure', { method: 'POST' })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Drift monitoring setup failed.')
      const status = await fetchJson<DriftStatus>('/api/drift/status')
      setDriftStatus(status)
      if (result.failed_count > 0) {
        const failures = (result.failures as Array<{ dataset_name: string; error: string }>)
          .map((failure) => `${failure.dataset_name}: ${failure.error}`)
          .join(' ')
        setDriftActionError(`Configured ${result.configured_count} dataset(s); setup failed for ${result.failed_count}: ${failures}`)
      } else if (result.configured_count === 0) {
        setDriftActionError('No RUL candidate datasets were found to configure.')
      } else {
        setDriftActionMessage(`Configured drift monitoring for ${result.configured_count} RUL dataset(s).`)
      }
    } catch (error) {
      setDriftActionError(error instanceof Error ? error.message : 'Drift monitoring setup failed.')
    } finally {
      setDriftActionBusy(false)
    }
  }

  const handleCheckDrift = async () => {
    setDriftActionBusy(true)
    setDriftActionError(null)
    setDriftActionMessage(null)
    try {
      const response = await apiFetch('/api/drift/check', { method: 'POST' })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Drift check failed.')
      const status = await fetchJson<DriftStatus>('/api/drift/status')
      setDriftStatus(status)
      if (result.error_count > 0) {
        const errors = (result.processed_batches as Array<{ file_name: string; error?: string }>)
          .filter((batch) => batch.error)
          .map((batch) => `${batch.file_name}: ${batch.error}`)
          .join(' ')
        setDriftActionError(`${result.error_count} feed batch(es) could not be checked. ${errors}`)
      } else if (result.processed_count === 0) {
        setDriftActionMessage('No new CSV batches found. The scheduled scan continues every minute.')
      } else {
        setDriftActionMessage(`Checked ${result.processed_count} new CSV batch(es).`)
      }
    } catch (error) {
      setDriftActionError(error instanceof Error ? error.message : 'Drift check failed.')
    } finally {
      setDriftActionBusy(false)
    }
  }

  const handlePredict = async () => {
    try {
      const response = await apiFetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...predictionValues,
          dataset_id: selectedDatasetId,
          experiment_id: selectedExperimentId,
        }),
      })
      const result = await response.json()
      if (!response.ok) {
        throw new Error(result.detail || 'Prediction failed')
      }
      setPredictionResult(result)
      setPredictions(await fetchJson<Overview['recent_predictions']>('/api/predictions'))
      setTrainingStatus(`Prediction complete using experiment ${result.experiment_id} (${result.model_used}).`)
    } catch (error) {
      setTrainingStatus(error instanceof Error ? error.message : 'Prediction failed.')
    }
  }

  const handleEvaluate = async (experimentId: number) => {
    if (selectedDatasetId === null) return
    try {
      const response = await apiFetch(
        `/api/evaluate?experiment_id=${experimentId}&dataset_id=${selectedDatasetId}`,
        { method: 'POST' },
      )
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Evaluation failed')
      setEvaluation(result as Evaluation)
      const datasetName = datasets.find((dataset) => dataset.id === selectedDatasetId)?.name ?? 'the selected dataset'
      setTrainingStatus(`Evaluated experiment ${experimentId} on ${datasetName}.`)
    } catch (error) {
      setTrainingStatus(error instanceof Error ? error.message : 'Evaluation failed.')
    }
  }

  const targetEntries = overview?.target_distribution ? Object.entries(overview.target_distribution) : []
  const modelMetrics = overview?.model_performance ?? {}
  const modelName = overview?.latest_model?.algorithm ?? 'No model yet'
  const performanceMetrics = [
    'accuracy',
    'precision',
    'recall',
    'f1_score',
    'f2_score',
    'specificity',
    'balanced_accuracy',
    'roc_auc',
    'average_precision',
  ]
    .flatMap((metric) => {
      const value = modelMetrics[metric]
      return typeof value === 'number' && Number.isFinite(value) ? [{ metric, value }] : []
    })
  const confusionMatrix = Array.isArray(modelMetrics.confusion_matrix) ? modelMetrics.confusion_matrix : null
  const confusionLabels = [
    ['True negative', 'False positive'],
    ['False negative', 'True positive'],
  ]
  const confusionCells = confusionMatrix?.flatMap((row, rowIndex) =>
    row.map((count, columnIndex) => ({
      label: confusionLabels[rowIndex]?.[columnIndex] ?? 'Value',
      count: Number(count),
      correct: rowIndex === columnIndex,
    })),
  ) ?? []
  const maxFeatureImportance = Math.max(
    0,
    ...(explainability?.top_features.map((item) => Math.max(0, item.importance)) ?? []),
  )
  const defaultDatasetId = getDefaultDatasetId(datasets)
  const selectedDataset = datasets.find((dataset) => dataset.id === selectedDatasetId)
  const rulConfiguration = {
    ...getDefaultRulConfiguration(selectedDataset),
    ...(selectedDatasetId === null ? {} : rulConfigurations[selectedDatasetId]),
  }
  const updateRulConfiguration = <K extends keyof RulConfiguration>(
    key: K,
    value: RulConfiguration[K],
  ) => {
    if (selectedDatasetId === null) return
    setRulConfigurations((current) => ({
      ...current,
      [selectedDatasetId]: { ...current[selectedDatasetId], [key]: value },
    }))
  }
  const failurePredictionDataset = datasets.find((dataset) =>
    dataset.task_type === 'classification'
      && Boolean(dataset.target_column)
      && dataset.capabilities.includes('failure_prediction')
      && dataset.row_count >= 8,
  )
  const canEjectDataset = defaultDatasetId !== null
    && selectedDatasetId !== null
    && selectedDatasetId !== defaultDatasetId
  const isRulDataset = selectedDataset?.task_type === 'rul_candidate'
    || Boolean(selectedDataset?.capabilities.includes('rul_data_candidate'))
  const canTrain = selectedDataset?.task_type === 'classification'
    && Boolean(selectedDataset.target_column)
    && selectedDataset.row_count >= 8
  const canTrainRul = selectedDataset !== undefined
    && Boolean(rulConfiguration.assetColumn && rulConfiguration.timeColumn)
    && (rulConfiguration.targetSource === 'target'
      ? Boolean(rulConfiguration.targetColumn)
      : rulConfiguration.targetSource === 'failure_time'
        ? Boolean(rulConfiguration.failureTimeColumn)
        : selectedDataset.rul_schema?.target_strategy === 'run_to_failure_endpoints')
  const showRulTraining = selectedDataset !== undefined
    && (selectedDataset.capabilities.includes('rul_data_candidate')
      || (selectedDataset.columns ?? []).some((column) => /rul|remaining.?useful.?life|failure.?timestamp|end.?of.?life/i.test(column)))
  const canPredictRul = Boolean(
    rulTrainingResult?.validation.quality_gate_passed
      && rulTrainingResult.feature_columns.every((column) => {
        const value = rulFeatureValues[column]?.trim()
        if (!value) return false
        return !rulTrainingResult.numeric.includes(column) || Number.isFinite(Number(value))
      }),
  )
  const futurePredictionColumns = rulStatus?.asset_column && rulStatus.time_column
    ? [rulStatus.asset_column, rulStatus.time_column, ...(rulStatus.feature_columns ?? [])]
    : []
  const futurePredictionDatasets = rulStatus?.available
    && rulStatus.dataset_id === selectedDatasetId
    && futurePredictionColumns.length > 2
    ? datasets.filter((dataset) => (
      dataset.id !== selectedDatasetId
      && futurePredictionColumns.every((column) => dataset.columns?.includes(column))
      && dataset.rul_schema?.target_strategy !== 'run_to_failure_endpoints'
    ))
    : []
  const futurePredictionDatasetId = futurePredictionDatasets.some(
    (dataset) => dataset.id === rulPredictionDatasetId,
  )
    ? rulPredictionDatasetId
    : futurePredictionDatasets[0]?.id ?? null
  const activeRulForecast = rulStatus?.available
    && rulStatus.dataset_id === selectedDatasetId
    && rulDatasetPrediction !== null
    && rulDatasetPrediction.training_dataset_id === rulStatus.dataset_id
    && rulDatasetPrediction.experiment_id === rulStatus.experiment_id
    && rulDatasetPrediction.dataset_id === futurePredictionDatasetId
    ? rulDatasetPrediction
    : null
  const rulForecastMedian = activeRulForecast
    ? getMedian(activeRulForecast.predictions.map((prediction) => prediction.estimate))
    : null
  const rulForecastDisplay = activeRulForecast && rulForecastMedian !== null
    ? toRulDisplayValue(rulForecastMedian, activeRulForecast.unit)
    : null
  const rulForecastTestMaeDisplay = activeRulForecast && rulStatus?.metrics
    ? toRulDisplayValue(rulStatus.metrics.test_mae, activeRulForecast.unit)
    : null
  const rulPredictionDisplay = rulPredictionResult
    ? toRulDisplayValue(rulPredictionResult.estimate, rulPredictionResult.unit)
    : null
  const rulDisplayTargetUnit = toRulDisplayValue(0, rulStatus?.target_unit ?? 'life')
  const rulMetricUnit = rulTrainingResult?.target_unit
    ?? selectedDataset?.rul_schema?.target_unit
    ?? 'cycles'
  const rulDisplayMetricUnit = toRulDisplayValue(0, rulMetricUnit).unit
  const rulMetrics = rulTrainingResult?.metrics ?? rulStatus?.metrics
  const rulChartRows: Array<{ label: string; value: number; baseline?: boolean }> = rulMetrics ? [
    { label: 'Validation MAE', value: toRulDisplayValue(rulMetrics.validation_mae, rulMetricUnit).value },
    { label: 'Test MAE', value: toRulDisplayValue(rulMetrics.test_mae, rulMetricUnit).value },
    {
      label: 'Median baseline',
      value: toRulDisplayValue(rulMetrics.baseline_test_mae, rulMetricUnit).value,
      baseline: true,
    },
  ].filter((item) => Number.isFinite(item.value)) : []
  const rulChartMax = Math.max(0, ...rulChartRows.map((item) => item.value))
  const selectedExperiment = experiments.find((experiment) => experiment.id === selectedExperimentId)
  const latestDatasetExperiment = experiments
    .filter((experiment) => experiment.dataset_id === selectedDatasetId
      && !['failed', 'invalidated_target_leakage'].includes(experiment.status))
    .sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at))[0]
  const classificationChartMetrics = latestDatasetExperiment?.task_type === 'classification'
    ? ([
      ['F1 score', latestDatasetExperiment.metrics.f1_score],
      ['Precision', latestDatasetExperiment.metrics.precision],
      ['Recall', latestDatasetExperiment.metrics.recall],
      ['ROC-AUC', latestDatasetExperiment.metrics.roc_auc],
      ['Specificity', latestDatasetExperiment.metrics.specificity],
    ] as const).flatMap(([label, value]) => typeof value === 'number' && Number.isFinite(value)
      ? [{ label, value }]
      : [])
    : []
  const activeExperiments = experiments.filter((experiment) =>
    experiment.dataset_id === selectedDatasetId && experiment.task_type === 'classification',
  )
  const canPredict = canTrain
    && selectedExperiment?.dataset_id === selectedDatasetId
    && selectedExperiment.status !== 'invalidated_target_leakage'
  const selectedOverview = overview?.active_dataset.id === selectedDatasetId ? overview : null
  const selectedPreprocessing = preprocessing?.dataset_id === selectedDatasetId ? preprocessing : null
  const missingValueCount = selectedOverview?.missing_value_count
    ?? selectedDataset?.missing_value_count
    ?? Object.values(selectedPreprocessing?.missing_values ?? {}).reduce((total, count) => total + count, 0)
  const duplicateRowCount = selectedOverview?.duplicate_record_count
    ?? selectedDataset?.duplicate_count
    ?? selectedPreprocessing?.duplicate_rows
    ?? 0
  const hasQualityData = Boolean(selectedDataset || selectedOverview || selectedPreprocessing)
  const preprocessingStatus = hasQualityData
    ? missingValueCount + duplicateRowCount > 0
      ? 'Review recommended'
      : 'Checks passed'
    : 'Checking data'
  const numericFeatureCount = selectedPreprocessing
    ? Object.keys(selectedPreprocessing.numeric_summary).length
    : null
  const categoricalFeatureCount = selectedPreprocessing
    ? selectedPreprocessing.feature_columns.filter((feature) => !(feature in selectedPreprocessing.numeric_summary)).length
    : null
  const predictionValues = selectedPreprocessing?.dataset_id === selectedDatasetId
    ? Object.fromEntries(
      selectedPreprocessing.feature_columns.map((feature) => {
        const numeric = selectedPreprocessing.numeric_summary[feature]
        const fallback = numeric
          ? numeric.mean ?? numeric.min ?? 0
          : selectedPreprocessing.categorical_options[feature]?.[0] ?? ''
        return [feature, prediction[feature] ?? fallback]
      }),
    )
    : {}

  return (
    <div className="app-shell">
      {uploadDialog && (
        <div className="upload-scan-backdrop">
          <section className="upload-scan-dialog" role="dialog" aria-modal="true" aria-labelledby="upload-scan-title">
            <p className="eyebrow">Dataset validation</p>
            <h2 id="upload-scan-title">
              {uploadDialog.phase === 'scanning'
                ? 'Scanning File – Please Wait...'
                : uploadDialog.results?.every((result) => result.accepted)
                  ? 'File Accepted – Dataset Successfully Validated!'
                  : uploadDialog.results?.some((result) => result.accepted)
                    ? 'Dataset Scan Complete'
                    : 'File Rejected – Dataset Not Compatible!'}
            </h2>
            {uploadDialog.phase === 'scanning' ? (
              <>
                <p>Checking each selected CSV with the backend validator.</p>
                <div className="upload-progress-track" role="progressbar" aria-label="Scanning CSV files">
                  <span />
                </div>
                <ul className="upload-outcome-list">
                  {uploadDialog.files.map((file) => (
                    <li key={`${file.name}-${file.lastModified}`}>
                      <span>{file.name}</span>
                      <small>{(file.size / (1024 * 1024)).toFixed(1)} MB</small>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <ul className="upload-outcome-list">
                {uploadDialog.results?.map((result, index) => (
                  <li className={result.accepted ? 'upload-accepted' : 'upload-rejected'} key={`${result.filename}-${index}`}>
                    <span>
                      <strong>{result.accepted ? 'Accepted' : 'Rejected'} · {result.filename}</strong>
                      <small>
                        {result.message}
                        {result.fileSizeBytes !== undefined && ` · ${(result.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB`}
                      </small>
                    </span>
                  </li>
                ))}
              </ul>
            )}
            {uploadDialog.phase === 'results' && (
              <button type="button" className="primary-button upload-scan-close" onClick={() => setUploadDialog(null)}>
                Close
              </button>
            )}
          </section>
        </div>
      )}
      <aside className="sidebar">
        <div className="brand-block">
          <div className="brand-dot" />
          <div>
            <p className="eyebrow">Predictive maintenance</p>
            <h2>IronPulse</h2>
          </div>
        </div>

        <nav className="nav" aria-label="Main navigation">
          {[
            ['Overview', 'overview'],
            ['Live Monitoring', 'live-monitoring'],
            ['Dataset Explorer', 'dataset-explorer'],
            ['Preprocessing', 'preprocessing'],
            ['Model Lab', 'model-lab'],
            ['Compare', 'compare'],
            ['Prediction', 'prediction'],
            ['Explainability', 'explainability'],
            ['Reports', 'reports'],
          ].map(([label, sectionId]) => (
            sectionId === 'live-monitoring'
              ? (
                <a key={sectionId} className="nav-item" href="/live-monitoring">
                  {label}
                </a>
              )
              : (
                <button
                  key={sectionId}
                  className={activeSection === sectionId ? 'nav-item active' : 'nav-item'}
                  type="button"
                  aria-pressed={activeSection === sectionId}
                  onClick={() => {
                    setActiveSection(sectionId)
                    document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                  }}
                >
                  {label}
                </button>
              )
          ))}
        </nav>

        <div className="system-card">
          <div className="system-card-heading">
            <span className="system-card-indicator" aria-hidden="true" />
            <div>
              <p className="eyebrow">System status</p>
              <strong>Prototype · advisory</strong>
            </div>
          </div>
          <p className="system-card-copy">
            Synthetic data is labeled. Outputs are not certified safety guidance.
          </p>
          <ul className="system-status-list" aria-label="Capability status">
            <li>
              <span>RUL estimates</span>
              <strong className={rulStatus ? (rulStatus.available ? 'available' : 'unavailable') : 'checking'}>
                {rulStatus ? (rulStatus.available ? 'Available' : 'Unavailable') : 'Checking'}
              </strong>
            </li>
            <li>
              <span>Drift monitoring</span>
              <strong className={driftStatus ? (driftStatus.available ? 'available' : 'unavailable') : 'checking'}>
                {driftStatus ? (driftStatus.available ? 'Monitoring' : 'Not configured') : 'Checking'}
              </strong>
            </li>
          </ul>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-heading">
            <p className="eyebrow">Operations dashboard</p>
            <h1>IronPulse Operations</h1>
          </div>
          <div className="topbar-upload-controls">
            <div className="topbar-actions">
              <div className="active-dataset-field">
                <label htmlFor="active-dataset-select">Active dataset</label>
                <div className="active-dataset-select-row">
                  <div className="active-dataset-picker" ref={datasetPickerRef}>
                    <button
                      id="active-dataset-select"
                      ref={datasetPickerTriggerRef}
                      type="button"
                      className="active-dataset-trigger"
                      aria-haspopup="listbox"
                      aria-expanded={datasetPickerOpen}
                      aria-controls="active-dataset-options"
                      onClick={() => {
                        if (datasetPickerOpen) setDatasetPickerOpen(false)
                        else openDatasetPicker()
                      }}
                      onKeyDown={(event) => {
                        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                          event.preventDefault()
                          openDatasetPicker()
                        }
                      }}
                    >
                      <span>{datasets.find((dataset) => dataset.id === selectedDatasetId)?.name ?? 'Select a dataset'}</span>
                      <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                        <path d="m5 7.5 5 5 5-5" />
                      </svg>
                    </button>
                    {datasetPickerOpen && (
                      <div
                        id="active-dataset-options"
                        ref={datasetPickerListRef}
                        className="active-dataset-options"
                        role="listbox"
                        tabIndex={0}
                        aria-label="Available datasets"
                        aria-activedescendant={`active-dataset-option-${datasets[activeDatasetOptionIndex]?.id ?? ''}`}
                        onKeyDown={handleDatasetPickerKeyDown}
                      >
                        {datasets.map((dataset, index) => (
                          <div
                            id={`active-dataset-option-${dataset.id}`}
                            key={dataset.id}
                            ref={(element) => { datasetOptionRefs.current[index] = element }}
                            className={[
                              'active-dataset-option',
                              dataset.id === selectedDatasetId ? 'selected' : '',
                              index === activeDatasetOptionIndex ? 'active' : '',
                            ].filter(Boolean).join(' ')}
                            role="option"
                            aria-selected={dataset.id === selectedDatasetId}
                            onClick={() => selectDatasetFromPicker(dataset.id)}
                          >
                            {dataset.name}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    className="eject-dataset-button"
                    disabled={!canEjectDataset || uploading}
                    title={defaultDatasetId === null
                      ? 'Default.csv must be available to eject this dataset.'
                      : canEjectDataset
                        ? 'Switch to Default.csv; keep this dataset saved.'
                        : 'Default.csv is active and cannot be ejected.'}
                    aria-label="Eject active dataset and switch to Default.csv"
                    onClick={handleEjectDataset}
                  >
                    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <path d="M4 19h16M6.5 15h11L12 7l-5.5 8Z" />
                    </svg>
                    <span>Eject</span>
                  </button>
                </div>
              </div>
              <button
                type="button"
                className="primary-button"
                disabled={isRulDataset ? !canTrainRul || rulTraining : !canTrain}
                onClick={isRulDataset ? () => void handleTrainRul() : handleTrain}
              >
                <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <path d="M10 2.5v2M10 15.5v2M17.5 10h-2M4.5 10h-2m12.803-5.303-1.414 1.414M6.111 13.889l-1.414 1.414m10.606 0-1.414-1.414M6.111 6.111 4.697 4.697" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                  <circle cx="10" cy="10" r="3.25" stroke="currentColor" strokeWidth="1.5" />
                </svg>
                <span>{rulTraining ? 'Training RUL model…' : isRulDataset ? 'Train RUL model' : 'Train model'}</span>
              </button>
            </div>
            <div
              className={`upload-dropzone${uploadDropActive ? ' drag-active' : ''}${uploading ? ' is-uploading' : ''}`}
              onDragEnter={(event) => {
                event.preventDefault()
                setUploadDropActive(true)
              }}
              onDragOver={(event) => {
                event.preventDefault()
                setUploadDropActive(true)
              }}
              onDragLeave={(event) => {
                event.preventDefault()
                setUploadDropActive(false)
              }}
              onDrop={handleUploadDrop}
            >
              <input
                type="file"
                accept=".csv,.txt,.zip,text/csv,text/plain,application/zip"
                multiple
                aria-label="Choose CSV datasets to upload"
                disabled={uploading}
                onChange={handleUpload}
              />
              <span className="upload-dropzone-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none">
                <path d="M12 15V4m0 0 4 4m-4-4L8 8M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" />
              </svg>
              </span>
              <span className="upload-dropzone-label">
                <strong>{uploading ? 'Scanning datasets...' : 'Drop CSV or TXT files here'}</strong>
              <small>
                <span className="upload-browse-prompt">Browse files</span>
                <span aria-hidden="true"> · </span>
                CSV, TXT, or ZIP, multiple files supported
              </small>
              </span>
              {uploading && <span className="upload-dropzone-spinner" aria-hidden="true" />}
            </div>
          </div>
        </header>

        <section className="stats-grid" id="overview">
          <article className="stat-card accent">
            <div className="stat-card-heading">
              <span>Active dataset</span>
              <span className="stat-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none">
                  <ellipse cx="12" cy="5" rx="8" ry="3" />
                  <path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3" />
                </svg>
              </span>
            </div>
            <strong>{overview?.active_dataset?.name ?? 'Loading...'}</strong>
            <small className="dataset-source">
              {overview?.active_dataset?.source ?? 'N/A'}
              {overview && ` · ${(overview.file_size_bytes / (1024 * 1024)).toFixed(2)} MB`}
            </small>
            <small className="dataset-source">
              Validation: {overview?.validation_status ?? 'checking'} · {overview?.active_dataset?.task_type ?? 'dataset'}
            </small>
          </article>
          <article className="stat-card numeric-stat">
            <div className="stat-card-heading">
              <span>Total records</span>
              <span className="stat-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none">
                  <path d="M4 19V5m0 14h16M8 15l4-4 3 3 5-6" />
                  <path d="M16 8h4v4" />
                </svg>
              </span>
            </div>
            <strong>{(overview?.total_records ?? 0).toLocaleString()}</strong>
            <small>Rows in selected dataset</small>
          </article>
          <article className="stat-card numeric-stat">
            <div className="stat-card-heading">
              <span>Features</span>
              <span className="stat-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none">
                  <rect x="4" y="4" width="6" height="6" rx="1.5" />
                  <rect x="14" y="4" width="6" height="6" rx="1.5" />
                  <rect x="4" y="14" width="6" height="6" rx="1.5" />
                  <rect x="14" y="14" width="6" height="6" rx="1.5" />
                </svg>
              </span>
            </div>
            <strong>{(overview?.feature_count ?? 0).toLocaleString()}</strong>
            <small>Model inputs</small>
          </article>
          <article className={`stat-card numeric-stat ${overview?.missing_value_count ? 'danger' : 'healthy'}`}>
            <div className="stat-card-heading">
              <span>Missing values</span>
              <span className="stat-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none">
                  <path d="M12 3 20 6v5c0 5-3.4 8.3-8 10-4.6-1.7-8-5-8-10V6l8-3Z" />
                  <path d="m8.5 12 2.2 2.2 4.8-4.8" />
                </svg>
              </span>
            </div>
            <strong>{(overview?.missing_value_count ?? 0).toLocaleString()}</strong>
            <small>{overview?.missing_value_count ? 'Review data quality' : 'No missing data detected'}</small>
          </article>
        </section>

        <section className="content-grid lower-grid safety-status-grid" aria-label="Model safety and monitoring status">
          <article className="panel safety-status-panel">
            <div className="panel-header">
              <h3>Remaining useful life</h3>
              <span className={`quality-badge ${rulStatus?.available ? 'good' : ''}`}>
                {rulStatus?.available ? 'Validated model' : 'Unavailable'}
              </span>
            </div>
            {activeRulForecast && rulForecastDisplay !== null && (
              <div className="safety-rul-estimate" role="status" aria-live="polite">
                <span>Median predicted remaining life</span>
                <strong>
                  {rulForecastDisplay.value.toFixed(1)} <span>{rulForecastDisplay.unit}</span>
                </strong>
                <small>
                  Across {activeRulForecast.prediction_count} assets in {activeRulForecast.dataset_name}. Advisory estimate only.
                  {rulForecastDisplay.convertedFromCycles && ' Converted using 1 cycle per hour.'}
                </small>
              </div>
            )}
            <p>{rulStatus?.message ?? 'RUL unavailable — additional time-series data required'}</p>
            <small>
              {activeRulForecast
                ? `Test MAE: ${rulForecastTestMaeDisplay?.value.toFixed(1) ?? 'N/A'} ${rulForecastTestMaeDisplay?.unit ?? activeRulForecast.unit}. ${rulStatus?.reason ?? ''}`
                : rulStatus?.reason ?? 'Configure asset, time, target, and units in the RUL regression workflow.'}
            </small>
            {rulStatus?.available && (!activeRulForecast || rulForecastMedian === null) && (
              <div className="safety-rul-prompt">
                <p>
                  {futurePredictionDatasetId === null
                    ? 'Select a compatible partial-history dataset to calculate remaining life.'
                    : `Generate an estimate using ${datasets.find((dataset) => dataset.id === futurePredictionDatasetId)?.name ?? 'the compatible dataset'}.`}
                </p>
                {futurePredictionDatasetId !== null && (
                  <button
                    type="button"
                    className="secondary-button"
                    disabled={rulDatasetPredicting}
                    onClick={() => void handlePredictRulDataset(futurePredictionDatasetId)}
                  >
                    {rulDatasetPredicting ? 'Calculating remaining life…' : 'Calculate remaining life'}
                  </button>
                )}
              </div>
            )}
          </article>
          <article className="panel safety-status-panel">
            <div className="panel-header">
              <h3>Data drift monitoring</h3>
              <span className={`quality-badge ${driftStatus?.available ? 'good' : ''}`}>
                {driftStatus?.available
                  ? `${driftStatus.configured_count} monitored`
                  : driftStatus?.candidate_count
                    ? 'Setup required'
                    : 'Not configured'}
              </span>
            </div>
            <p>{driftStatus?.message ?? 'Drift monitoring is unavailable until a reference profile and data feed are configured.'}</p>
            {driftStatus && driftStatus.candidate_count > 0 && (
              <>
                <small>
                  Each RUL dataset is its own baseline. Drop CSV batches containing the baseline sensor columns into
                  {' '}<code>data/drift_feed/&lt;dataset_id&gt;/</code>. Files are checked every
                  {' '}{Math.round(driftStatus.poll_interval_seconds / 60)} minute(s) and processed once.
                  {' '}Drift is flagged at PSI ≥ {driftStatus.psi_threshold} or a missing-rate shift ≥
                  {' '}{Math.round(driftStatus.missing_rate_threshold * 100)}%.
                </small>
                <ul className="drift-dataset-list" aria-label="RUL drift feed folders">
                  {driftStatus.datasets.map((dataset) => (
                    <li key={dataset.dataset_id}>
                      <strong>{dataset.dataset_name}</strong>
                      <span>{dataset.configured ? dataset.feed_directory : 'Not configured'}</span>
                      {dataset.latest_batch && (
                        <small>
                          {dataset.latest_batch.file_name}: {dataset.latest_batch.status}
                          {dataset.latest_batch.result.drifted_features?.length
                            ? ` · Drifted: ${dataset.latest_batch.result.drifted_features.join(', ')}`
                            : ''}
                          {dataset.latest_batch.error ? ` · ${dataset.latest_batch.error}` : ''}
                        </small>
                      )}
                      {dataset.last_checked_at && <small>Last checked: {dataset.last_checked_at}</small>}
                      {dataset.last_error && <small className="report-error">{dataset.last_error}</small>}
                    </li>
                  ))}
                </ul>
              </>
            )}
            {driftActionMessage && <small role="status">{driftActionMessage}</small>}
            {driftActionError && <p className="report-error" role="alert">{driftActionError}</p>}
            <button
              type="button"
              className="secondary-button"
              disabled={driftActionBusy || !driftStatus || driftStatus.candidate_count === 0}
              onClick={() => void (driftStatus?.available ? handleCheckDrift() : handleConfigureDrift())}
            >
              {driftActionBusy
                ? 'Working…'
                : driftStatus?.available
                  ? 'Check drift now'
                  : 'Configure all RUL datasets'}
            </button>
            <small>Drift results are advisory and do not imply a certified safety limit.</small>
          </article>
        </section>

        <section className="content-grid overview-grid">
          <div className="panel large-panel">
            <div className="panel-header">
              <h3>{selectedDataset?.task_type === 'classification' ? 'Target class distribution' : 'Sensor data profile'}</h3>
              <span className="model-badge">{modelName}</span>
            </div>
            <div className="distribution-summary">
              <div className="distribution-total">
                <span>Records analyzed</span>
                <strong>{(overview?.total_records ?? 0).toLocaleString()}</strong>
              </div>
              <span className="distribution-target">
                {selectedDataset?.target_column ? `Target · ${selectedDataset.target_column}` : 'No verified binary target'}
              </span>
            </div>
            <div className="distribution-bars">
              {selectedDataset?.task_type !== 'classification' ? (
                <div className="dataset-capability-notice">
                  <p>
                    {selectedDataset?.task_type === 'rul_candidate' ? (
                      <>
                        Detected target <strong>{selectedDataset.target_column ?? 'RUL'}</strong> is a continuous remaining-useful-life value, not a verified 0/1 failure label. Use the RUL regression workflow below for remaining-life estimates; failure prediction requires a labeled classification dataset.
                      </>
                    ) : (
                      <>
                        This dataset is accepted for {selectedDataset?.task_type?.replace(/_/g, ' ') ?? 'sensor analysis'}, but it does not have a verified 0/1 failure label. Failure prediction training requires a labeled classification dataset.
                      </>
                    )}
                  </p>
                  {failurePredictionDataset && (
                    <button
                      type="button"
                      className="text-button dataset-switch-button"
                      onClick={() => handleSelectDataset(failurePredictionDataset.id)}
                    >
                      Use {failurePredictionDataset.name} for failure prediction
                    </button>
                  )}
                </div>
              ) : targetEntries.length > 0 ? (
                targetEntries.map(([label, value]) => {
                  const percentage = overview?.total_records
                    ? (value / overview.total_records) * 100
                    : 0
                  const className = label === '1' ? 'failure' : 'normal'
                  const classLabel = label === '1' ? 'Positive class' : 'Negative class'

                  return (
                    <div key={label} className={`bar-row ${className}`}>
                      <div className="bar-row-heading">
                        <div className="bar-label">
                          <span className="bar-marker">{label}</span>
                          <div>
                            <strong>{classLabel}</strong>
                            <small>Target class</small>
                          </div>
                        </div>
                        <div className="bar-value">
                          <strong>{percentage.toFixed(1)}%</strong>
                          <small>{value.toLocaleString()} rows</small>
                        </div>
                      </div>
                      <div
                        className="bar-track"
                        role="progressbar"
                        aria-label={`${classLabel} records`}
                        aria-valuenow={percentage}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      >
                        <div className="bar-fill" style={{ width: `${percentage}%` }} />
                      </div>
                    </div>
                  )
                })
              ) : (
                <p>No validated class distribution is available for this dataset.</p>
              )}
            </div>
            {selectedDataset?.capabilities?.length ? (
              <div className="capability-list" aria-label="Dataset analysis capabilities">
                {selectedDataset.capabilities.map((capability) => (
                  <span className="capability-chip" key={capability}>{capability.replace(/_/g, ' ')}</span>
                ))}
              </div>
            ) : null}
          </div>

          <div className="panel">
            <div className="panel-header">
              <h3>Latest model</h3>
              <span className="chart-caption">Validation metrics</span>
            </div>
            {performanceMetrics.length > 0 ? (
              <>
                <div className="chart-list performance-chart" role="list" aria-label="Model evaluation scores">
                  {performanceMetrics.map(({ metric, value }) => (
                    <MetricBar
                      key={metric}
                      label={formatLabel(metric)}
                      fillPercent={value * 100}
                      valueLabel={value.toFixed(3)}
                    />
                  ))}
                </div>
                {confusionCells.length === 4 && (
                  <div className="confusion-chart-wrap">
                    <span className="chart-caption">Confusion matrix · actual vs predicted</span>
                    <div className="confusion-chart" role="group" aria-label="Confusion matrix">
                      {confusionCells.map((cell) => (
                        <div
                          key={cell.label}
                          className={`confusion-cell ${cell.correct ? 'correct' : 'error'}`}
                        >
                          <span>{cell.label}</span>
                          <strong>{cell.count.toLocaleString()}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <p>Train a model to populate evaluation metrics.</p>
            )}
          </div>
        </section>

        <section className="content-grid lower-grid dataset-section" id="dataset-explorer">
          <div className="dataset-column">
            <div className="panel dataset-explorer-panel">
              <div className="panel-header dataset-explorer-header">
                <div className="dataset-explorer-heading">
                  <h3>Dataset explorer</h3>
                  <p>Choose a saved dataset to make it active.</p>
                </div>
                <span className="dataset-count-badge">
                  {datasets.length} {datasets.length === 1 ? 'dataset' : 'datasets'}
                </span>
              </div>
              <div className="dataset-list" role="region" aria-label="Available datasets" tabIndex={0}>
                {datasets.length > 0 ? (
                  datasets.map((dataset) => (
                    <button
                      key={dataset.id}
                      className={selectedDatasetId === dataset.id ? 'dataset-item selected' : 'dataset-item'}
                      type="button"
                      aria-pressed={selectedDatasetId === dataset.id}
                      onClick={() => handleSelectDataset(dataset.id)}
                    >
                      <div className="dataset-item-info">
                        <div className="dataset-item-heading">
                          <strong title={dataset.name}>{dataset.name}</strong>
                          {selectedDatasetId === dataset.id && <span className="dataset-active-chip">Active</span>}
                        </div>
                        <small>{dataset.source} · {dataset.task_type.replace(/_/g, ' ')}</small>
                      </div>
                      <span className="dataset-item-meta">
                        <strong>{dataset.row_count.toLocaleString()} rows</strong>
                        <small>{(dataset.file_size_bytes / (1024 * 1024)).toFixed(2)} MB</small>
                      </span>
                    </button>
                  ))
                ) : (
                  <p>No datasets available.</p>
                )}
              </div>
            </div>

            <div className="panel preprocessing-pipeline-panel" id="preprocessing">
              <div className="pipeline-panel-header">
                <div>
                  <span className="pipeline-kicker">MODEL PREPARATION</span>
                  <h3>Preprocessing pipeline</h3>
                  <p>
                    {selectedDataset?.name ?? selectedPreprocessing?.dataset_name ?? 'Selected dataset'}
                    {selectedDataset && ` · ${selectedDataset.row_count.toLocaleString()} rows`}
                  </p>
                </div>
                <span className={preprocessingStatus === 'Checks passed' ? 'quality-badge good' : 'quality-badge'}>
                  {preprocessingStatus}
                </span>
              </div>

              <ol className="pipeline-steps" aria-label="Model preprocessing stages">
                <li className="pipeline-step">
                  <div className="pipeline-step-top">
                    <span className="pipeline-step-number">01</span>
                    <span className="pipeline-stage-label">SOURCE</span>
                  </div>
                  <h4>Dataset selected</h4>
                  <p>{selectedDataset?.name ?? selectedPreprocessing?.dataset_name ?? 'Waiting for a dataset'}</p>
                  <small>
                    {selectedDataset
                      ? `${selectedDataset.row_count.toLocaleString()} rows · ${selectedPreprocessing?.feature_columns.length ?? selectedDataset.feature_count} features`
                      : 'Choose a dataset to begin.'}
                  </small>
                </li>

                <li className="pipeline-step">
                  <div className="pipeline-step-top">
                    <span className="pipeline-step-number">02</span>
                    <span className="pipeline-stage-label">VALIDATION</span>
                  </div>
                  <h4>Quality checks</h4>
                  <div className="pipeline-check-metrics">
                    <span className={missingValueCount > 0 ? 'attention' : ''}>
                      Missing <strong>{missingValueCount.toLocaleString()}</strong>
                    </span>
                    <span className={duplicateRowCount > 0 ? 'attention' : ''}>
                      Duplicates <strong>{duplicateRowCount.toLocaleString()}</strong>
                    </span>
                  </div>
                  <small>{hasQualityData ? 'Scanned from the selected dataset.' : 'Waiting for dataset scan.'}</small>
                </li>

                <li className="pipeline-step">
                  <div className="pipeline-step-top">
                    <span className="pipeline-step-number">03</span>
                    <span className="pipeline-stage-label">NUMERIC FIELDS</span>
                  </div>
                  <h4>Impute &amp; scale</h4>
                  <p>
                    {numericFeatureCount === null
                      ? 'Inspecting numeric fields…'
                      : `${numericFeatureCount} numeric features`}
                  </p>
                  <small>Median imputation and standard scaling during training.</small>
                </li>

                <li className="pipeline-step">
                  <div className="pipeline-step-top">
                    <span className="pipeline-step-number">04</span>
                    <span className="pipeline-stage-label">CATEGORICAL FIELDS</span>
                  </div>
                  <h4>Encode categories</h4>
                  <p>
                    {categoricalFeatureCount === null
                      ? 'Inspecting categorical fields…'
                      : `${categoricalFeatureCount} categorical features`}
                  </p>
                  <small>
                    {categoricalFeatureCount === 0
                      ? 'No categorical fields; encoding is skipped.'
                      : 'Most-frequent imputation and one-hot encoding during training.'}
                  </small>
                </li>
              </ol>
              <p className="pipeline-footnote">
                Model transformations run during training. The selected CSV is not modified.
              </p>
              {selectedPreprocessing?.recommended_actions?.length ? (
                <div className="recommendation-list">
                  <strong>Data recommendations</strong>
                  <ul>
                    {selectedPreprocessing.recommended_actions.map((recommendation) => (
                      <li key={recommendation}>{recommendation}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>

            <div className="panel measurement-profile-panel">
              <div className="panel-header">
                <h3>Measurement profile</h3>
                <span className="chart-caption">Selected dataset</span>
              </div>
              <p className="measurement-help">
                <span className="measurement-dot" aria-hidden="true" />
                Dot = average. Line = lowest to highest reading.
              </p>
              {preprocessing ? (
                <div
                  className="range-list"
                  role="region"
                  aria-label="Measurement profile ranges"
                  tabIndex={0}
                >
                  {Object.entries(preprocessing.numeric_summary).map(([feature, summary]) => {
                    const meanPosition = summary.min !== null
                      && summary.max !== null
                      && summary.mean !== null
                      && summary.max !== summary.min
                      ? ((summary.mean - summary.min) / (summary.max - summary.min)) * 100
                      : null
                    const useAi4iUnits = overview?.active_dataset.source === 'official'
                      || overview?.active_dataset.source === 'sample'
                      || overview?.active_dataset.source === 'synthetic'
                    const unit = useAi4iUnits ? AI4I_MEASUREMENT_UNITS[feature] : undefined

                    return (
                      <div className="range-row" key={feature}>
                        <div className="range-heading">
                          <strong>
                            {feature}
                            {unit && <small className="measurement-unit"> ({unit})</small>}
                          </strong>
                          <span>
                            Average {summary.mean === null ? 'n/a' : summary.mean.toFixed(1)}
                          </span>
                        </div>
                        <div
                          className="range-track"
                          role="img"
                          aria-label={`${feature} average ${summary.mean ?? 'n/a'}, minimum ${summary.min ?? 'n/a'}, maximum ${summary.max ?? 'n/a'}`}
                        >
                          {meanPosition !== null && (
                            <span className="range-marker" style={{ left: `${meanPosition}%` }} />
                          )}
                        </div>
                        <div className="range-values">
                          <span><small>Min</small>{summary.min === null ? 'n/a' : summary.min.toFixed(1)}</span>
                          <span><small>Max</small>{summary.max === null ? 'n/a' : summary.max.toFixed(1)}</span>
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <p>Loading measurement summary…</p>
              )}
            </div>
          </div>

          <div className="panel model-lab-panel" id="model-lab">
            <div className="panel-header model-lab-header">
              <div>
                <h3>Model laboratory</h3>
                <p className="panel-subtitle">Train models, track experiments, and evaluate results.</p>
              </div>
              <span className="model-badge">Active dataset · {overview?.active_dataset?.name ?? 'Loading…'}</span>
            </div>
            <div className="model-lab-content">
              {showRulTraining && selectedDataset && (
                <section className="rul-training-panel" aria-labelledby="rul-training-heading">
                  <div className="model-section-heading">
                    <h4 id="rul-training-heading">RUL regression</h4>
                    <p>
                      Map this dataset's asset, time, and remaining-life fields. Training and validation keep
                      complete assets separate to reduce leakage.
                    </p>
                  </div>
                  <div className="rul-schema-controls">
                    <label>
                      Asset ID column
                      <select
                        value={rulConfiguration.assetColumn}
                        onChange={(event) => updateRulConfiguration('assetColumn', event.target.value)}
                      >
                        <option value="">Select asset field</option>
                        {(selectedDataset.columns ?? []).map((column) => <option key={column}>{column}</option>)}
                      </select>
                    </label>
                    <label>
                      Time / cycle column
                      <select
                        value={rulConfiguration.timeColumn}
                        onChange={(event) => updateRulConfiguration('timeColumn', event.target.value)}
                      >
                        <option value="">Select time field</option>
                        {(selectedDataset.columns ?? []).map((column) => <option key={column}>{column}</option>)}
                      </select>
                    </label>
                    <label>
                      RUL label source
                      <select
                        value={rulConfiguration.targetSource}
                        onChange={(event) => updateRulConfiguration(
                          'targetSource',
                          event.target.value as RulConfiguration['targetSource'],
                        )}
                      >
                        <option value="target">Existing RUL target column</option>
                        <option value="failure_time">Derive from failure time</option>
                        {selectedDataset.rul_schema?.target_strategy === 'run_to_failure_endpoints' && (
                          <option value="run_to_failure">Derive from verified run-to-failure cycles</option>
                        )}
                      </select>
                    </label>
                    {rulConfiguration.targetSource === 'target' ? (
                      <label>
                        RUL target column
                        <select
                          value={rulConfiguration.targetColumn}
                          onChange={(event) => updateRulConfiguration('targetColumn', event.target.value)}
                        >
                          <option value="">Select RUL target</option>
                          {(selectedDataset.columns ?? []).map((column) => <option key={column}>{column}</option>)}
                        </select>
                      </label>
                    ) : rulConfiguration.targetSource === 'failure_time' ? (
                      <label>
                        Failure time column
                        <select
                          value={rulConfiguration.failureTimeColumn}
                          onChange={(event) => updateRulConfiguration('failureTimeColumn', event.target.value)}
                        >
                          <option value="">Select failure time</option>
                          {(selectedDataset.columns ?? []).map((column) => <option key={column}>{column}</option>)}
                        </select>
                      </label>
                    ) : (
                      <p className="model-safety-note">
                        RUL is derived as each engine’s final verified training cycle minus its current cycle. This option is available for recognized NASA C-MAPSS run-to-failure training files only.
                      </p>
                    )}
                    <label>
                      RUL unit
                      <select
                        value={rulConfiguration.targetUnit}
                        onChange={(event) => updateRulConfiguration('targetUnit', event.target.value)}
                      >
                        <option value="seconds">Seconds</option>
                        <option value="minutes">Minutes</option>
                        <option value="hours">Hours</option>
                        <option value="days">Days</option>
                        <option value="cycles">Cycles</option>
                      </select>
                    </label>
                    <label>
                      Regression model
                      <select value={rulAlgorithm} onChange={(event) => setRulAlgorithm(event.target.value)}>
                        <option value="random_forest_regressor">Random Forest Regressor</option>
                        <option value="extra_trees_regressor">Extra Trees Regressor</option>
                        <option value="gradient_boosting_regressor">Gradient Boosting Regressor</option>
                      </select>
                    </label>
                  </div>
                  <button
                    type="button"
                    className="primary-button model-train-button"
                    disabled={!canTrainRul || rulTraining}
                    onClick={() => void handleTrainRul()}
                  >
                    {rulTraining ? 'Training RUL model…' : 'Train RUL model'}
                  </button>
                  {rulTrainingError && <p className="report-error" role="alert">{rulTrainingError}</p>}
                  {rulMetrics && (
                    <div className="training-result-chart">
                      <span className="chart-caption">RUL error · lower is better</span>
                      <div className="chart-list" role="list" aria-label="RUL validation error comparison">
                        {rulChartRows.map((item) => (
                          <MetricBar
                            key={item.label}
                            label={item.label}
                            fillPercent={rulChartMax > 0 ? item.value / rulChartMax * 100 : 0}
                            valueLabel={`${item.value.toFixed(2)} ${rulDisplayMetricUnit}`}
                            variant={item.label === 'Test MAE'
                              ? rulMetrics.quality_gate_passed ? 'winner' : 'negative'
                              : item.baseline ? 'baseline' : ''}
                          />
                        ))}
                      </div>
                    </div>
                  )}
                  {rulTrainingResult && (
                    <div className="rul-training-results" aria-live="polite">
                      <div className="rul-result-heading">
                        <strong>
                          {rulTrainingResult.validation.quality_gate_passed
                            ? 'Held-out asset validation passed'
                            : 'Validation gate not passed'}
                        </strong>
                        <span>
                          {rulTrainingResult.validation.test_asset_count} test assets · {rulTrainingResult.metrics.test_rows} rows
                        </span>
                      </div>
                      <div className="rul-metrics">
                        <span>
                          Test MAE <strong>
                            {toRulDisplayValue(rulTrainingResult.metrics.test_mae, rulTrainingResult.target_unit).value.toFixed(2)} {rulDisplayMetricUnit}
                          </strong>
                        </span>
                        <span>
                          Baseline MAE <strong>
                            {toRulDisplayValue(rulTrainingResult.metrics.baseline_test_mae, rulTrainingResult.target_unit).value.toFixed(2)} {rulDisplayMetricUnit}
                          </strong>
                        </span>
                        <span>
                          Test RMSE <strong>
                            {toRulDisplayValue(rulTrainingResult.metrics.test_rmse, rulTrainingResult.target_unit).value.toFixed(2)} {rulDisplayMetricUnit}
                          </strong>
                        </span>
                      </div>
                      {!rulTrainingResult.validation.quality_gate_passed ? (
                        <p className="model-safety-note">
                          Estimates are disabled because the model did not beat the median-RUL baseline on held-out assets.
                        </p>
                      ) : (
                        <div className="rul-prediction-form">
                          <h5>Estimate from current sensor readings</h5>
                          <div className="rul-feature-inputs">
                            {rulTrainingResult.feature_columns.map((column) => (
                              <label key={column}>
                                {column}
                                <input
                                  type={rulTrainingResult.numeric.includes(column) ? 'number' : 'text'}
                                  step={rulTrainingResult.numeric.includes(column) ? 'any' : undefined}
                                  value={rulFeatureValues[column] ?? ''}
                                  onChange={(event) => setRulFeatureValues((current) => ({
                                    ...current,
                                    [column]: event.target.value,
                                  }))}
                                />
                              </label>
                            ))}
                          </div>
                          <button
                            type="button"
                            className="secondary-button rul-predict-button"
                            disabled={!canPredictRul || rulPredicting}
                            onClick={() => void handlePredictRul()}
                          >
                            {rulPredicting ? 'Estimating…' : 'Estimate remaining life'}
                          </button>
                          {rulPredictionError && <p className="report-error" role="alert">{rulPredictionError}</p>}
                          {rulPredictionResult && rulPredictionDisplay && (
                            <p className="rul-estimate" role="status">
                              Estimated remaining life: <strong>{rulPredictionDisplay.value.toFixed(2)} {rulPredictionDisplay.unit}</strong>
                              {rulPredictionDisplay.convertedFromCycles && ' · Converted using 1 cycle per hour'}
                              {' '}· Advisory only
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                  {rulStatus?.available && rulStatus.dataset_id === selectedDatasetId && (
                    <section className="rul-future-predictions" aria-labelledby="rul-future-heading">
                      <div className="model-section-heading">
                        <h5 id="rul-future-heading">Future failure outlook</h5>
                        <p>
                          Estimate remaining {rulDisplayTargetUnit.unit} for each asset using its latest sensor reading.
                          Lower estimates indicate less predicted time to failure.
                          {rulDisplayTargetUnit.convertedFromCycles && ' Cycle estimates are converted using 1 cycle per hour.'}
                        </p>
                      </div>
                      {futurePredictionDatasets.length > 0 ? (
                        <>
                          <div className="rul-future-controls">
                            <label htmlFor="rul-prediction-dataset">
                              Partial-history dataset
                              <select
                                id="rul-prediction-dataset"
                                value={futurePredictionDatasetId ?? ''}
                                onChange={(event) => {
                                  setRulPredictionDatasetId(Number(event.target.value))
                                  setRulDatasetPrediction(null)
                                  setRulDatasetPredictionError(null)
                                }}
                              >
                                {futurePredictionDatasets.map((dataset) => (
                                  <option key={dataset.id} value={dataset.id}>{dataset.name}</option>
                                ))}
                              </select>
                            </label>
                            <button
                              type="button"
                              className="secondary-button"
                              disabled={futurePredictionDatasetId === null || rulDatasetPredicting}
                              onClick={() => {
                                if (futurePredictionDatasetId !== null) {
                                  void handlePredictRulDataset(futurePredictionDatasetId)
                                }
                              }}
                            >
                              {rulDatasetPredicting ? 'Predicting future life…' : 'Predict future failure outlook'}
                            </button>
                          </div>
                          {rulDatasetPredictionError && (
                            <p className="report-error" role="alert">{rulDatasetPredictionError}</p>
                          )}
                          {activeRulForecast && (
                            <div className="rul-forecast-results" aria-live="polite">
                              <p className="rul-forecast-summary">
                                {activeRulForecast.prediction_count} assets · {activeRulForecast.dataset_name}
                                {' '}· Advisory estimate only
                                {toRulDisplayValue(0, activeRulForecast.unit).convertedFromCycles
                                  ? ' · Converted using 1 cycle per hour'
                                  : ''}
                              </p>
                              <RulForecastChart
                                prediction={activeRulForecast}
                                timeColumn={rulStatus.time_column ?? null}
                              />
                              <div className="rul-forecast-table-wrap" tabIndex={0} role="region" aria-label="Future remaining-life estimates">
                                <table className="rul-forecast-table">
                                  <thead>
                                    <tr>
                                      <th scope="col">Asset</th>
                                      <th scope="col">Latest time / cycle</th>
                                      <th scope="col">Estimated remaining life</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {activeRulForecast.predictions.map((item) => {
                                      const estimate = toRulDisplayValue(item.estimate, activeRulForecast.unit)
                                      return (
                                        <tr key={item.asset_id}>
                                          <th scope="row">{item.asset_id}</th>
                                          <td>{String(item.current_time)}</td>
                                          <td>{estimate.value.toFixed(2)} {estimate.unit}</td>
                                        </tr>
                                      )
                                    })}
                                  </tbody>
                                </table>
                              </div>
                            </div>
                          )}
                        </>
                      ) : (
                        <p className="model-safety-note">
                          Upload a separate partial-history dataset with the same asset, time, and sensor columns.
                          For NASA C-MAPSS, use the matching test_FD00x file. The training dataset is excluded because
                          it contains completed run-to-failure histories.
                        </p>
                      )}
                    </section>
                  )}
                  <p className="model-safety-note">
                    A passing baseline check is experimental evidence, not a site-approved accuracy threshold or safety guarantee.
                  </p>
                </section>
              )}
              <section className="model-training" aria-labelledby="training-heading">
                <div className="model-section-heading">
                  <h4 id="training-heading">Train a model</h4>
                  <p>Choose an algorithm for the active dataset.</p>
                </div>
                <div className="model-training-controls">
                  <label>
                    Model algorithm
                    <select
                      name="algorithm"
                      value={selectedAlgorithm}
                      onChange={(e) => setSelectedAlgorithm(e.target.value)}
                    >
                      <option value="logistic_regression">Logistic Regression</option>
                      <option value="decision_tree">Decision Tree</option>
                      <option value="random_forest">Random Forest</option>
                      <option value="extra_trees">Extra Trees</option>
                      <option value="gradient_boosting">Gradient Boosting</option>
                      <option value="knn">K-Nearest Neighbors</option>
                      <option value="svm">SVM</option>
                      <option value="naive_bayes">Gaussian Naive Bayes</option>
                    </select>
                  </label>
                  <button type="button" className="primary-button model-train-button" disabled={!canTrain} onClick={handleTrain}>
                    Run training
                  </button>
                </div>
                {!canTrain && (
                  <p className="model-safety-note">
                    Supervised training is disabled: select a validated binary classification dataset with enough examples.
                  </p>
                )}
                <p className="status-text" role="status" aria-live="polite">{trainingStatus}</p>
              </section>

              {evaluation && (
                <section className="evaluation-result" aria-labelledby="evaluation-heading">
                  <div className="evaluation-heading">
                    <div>
                      <h4 id="evaluation-heading">Evaluation results</h4>
                      <p>
                        {evaluation.algorithm.replace(/_/g, ' ')} ·{' '}
                        {datasets.find((dataset) => dataset.id === evaluation.dataset_id)?.name
                          ?? `Dataset ${evaluation.dataset_id}`}
                      </p>
                    </div>
                    <span className="evaluation-row-count">{evaluation.row_count.toLocaleString()} rows</span>
                  </div>
                  <div className="evaluation-metrics">
                    {Object.entries(evaluation.metrics).map(([metric, value]) => (
                      <div
                        className={Array.isArray(value) ? 'evaluation-metric matrix' : 'evaluation-metric'}
                        key={metric}
                      >
                        <span>{metric.replace(/_/g, ' ')}</span>
                        <strong>{Array.isArray(value) ? JSON.stringify(value) : Number(value).toFixed(4)}</strong>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {classificationChartMetrics.length > 0 && (
                <section className="training-result-chart" aria-labelledby="latest-training-metrics">
                  <div className="model-section-heading">
                    <h4 id="latest-training-metrics">Latest training metrics</h4>
                    <span className="chart-caption">Validation · higher is better</span>
                  </div>
                  <div className="chart-list" role="list" aria-label="Classification validation metrics">
                    {classificationChartMetrics.map((metric) => (
                      <MetricBar
                        key={metric.label}
                        label={metric.label}
                        fillPercent={metric.value * 100}
                        valueLabel={metric.value.toFixed(3)}
                      />
                    ))}
                  </div>
                </section>
              )}

              <section className="experiment-section" aria-labelledby="experiments-heading">
                <div className="model-section-heading experiment-section-heading">
                  <h4 id="experiments-heading">Recent experiments</h4>
                  <span>
                    Showing {Math.min(activeExperiments.length, 5)} of {activeExperiments.length}
                  </span>
                </div>
                {activeExperiments.length > 0 ? (
                  <div className="experiment-list">
                    {activeExperiments.slice(0, 5).map((experiment) => (
                      <article
                        className={selectedExperimentId === experiment.id
                          ? 'experiment-card selected'
                          : 'experiment-card'}
                        key={experiment.id}
                      >
                        <div className="experiment-summary">
                          <div className="experiment-info">
                            <strong>
                              #{experiment.id} · {experiment.algorithm.replace(/_/g, ' ')}
                            </strong>
                            <small>
                              Dataset {experiment.dataset_id} · {new Date(experiment.created_at).toLocaleString()}
                            </small>
                            {experiment.status === 'invalidated_target_leakage' && (
                              <small className="experiment-warning">Invalidated: included failure-mode labels</small>
                            )}
                          </div>
                          <div className="experiment-score">
                            <span>F1 score</span>
                            <strong>{experiment.metrics.f1_score?.toFixed(3) ?? 'n/a'}</strong>
                          </div>
                        </div>
                        <div className="experiment-actions">
                          <button
                            type="button"
                            className={selectedExperimentId === experiment.id
                              ? 'experiment-button selected'
                              : 'experiment-button'}
                            disabled={experiment.status === 'invalidated_target_leakage' || experiment.dataset_id !== selectedDatasetId}
                            onClick={() => setSelectedExperimentId(experiment.id)}
                          >
                            {selectedExperimentId === experiment.id ? 'Selected for prediction' : 'Use for prediction'}
                          </button>
                          <button
                            type="button"
                            className="experiment-button"
                            disabled={experiment.status === 'invalidated_target_leakage' || experiment.dataset_id !== selectedDatasetId}
                            onClick={() => void handleEvaluate(experiment.id)}
                          >
                            {experiment.status === 'invalidated_target_leakage' || experiment.dataset_id !== selectedDatasetId
                              ? 'Not evaluable'
                              : 'Evaluate on selected data'}
                          </button>
                        </div>
                      </article>
                    ))}
                  </div>
                ) : (
                  <p className="empty-experiments">No experiments yet. Run training to create your first result.</p>
                )}
              </section>
            </div>
          </div>
        </section>

        <section className="content-grid lower-grid">
          <div className="panel comparison-panel" id="compare">
            <div className="panel-header">
              <h3>Model comparison</h3>
              {comparison?.winner && <span className="winner-badge">Top: {formatLabel(comparison.winner)}</span>}
            </div>
            <div className="metric-stack">
              <button
                type="button"
                className="secondary-button"
                disabled={!canTrain}
                onClick={() => void loadComparison().catch((error) => setTrainingStatus(error.message))}
              >
                Compare algorithms
              </button>
              {comparison?.results?.length ? (
                <>
                  <span className="chart-caption">F2 score · higher is better</span>
                  <div className="chart-list comparison-chart" role="list" aria-label="Model F2 score comparison">
                    {[...comparison.results]
                      .sort((left, right) => (right.metrics.f2_score ?? 0) - (left.metrics.f2_score ?? 0))
                      .map((item) => {
                        const score = item.metrics.f2_score ?? 0
                        return (
                          <MetricBar
                            key={item.algorithm}
                            label={formatLabel(item.algorithm)}
                            fillPercent={score * 100}
                            valueLabel={score.toFixed(3)}
                            variant={item.algorithm === comparison.winner ? 'winner' : ''}
                          />
                        )
                      })}
                  </div>
                </>
              ) : (
                <p>{comparison?.reason ?? 'Compare multiple models on the validation split to rank candidate algorithms.'}</p>
              )}
            </div>
          </div>
        </section>

        <section className="content-grid lower-grid" id="explainability">
          <div className="panel">
            <div className="panel-header">
              <h3>Explainability</h3>
              <span className="chart-caption">Feature importance</span>
            </div>
            <div className="chart-list feature-chart" role="list" aria-label="Feature importance">
              {explainability?.top_features?.length ? (
                explainability.top_features.map((item) => (
                  <MetricBar
                    key={item.feature}
                    label={item.feature}
                    fillPercent={maxFeatureImportance > 0 ? Math.max(0, item.importance) / maxFeatureImportance * 100 : 0}
                    valueLabel={item.importance.toFixed(3)}
                    variant={item.importance < 0 ? 'negative' : ''}
                  />
                ))
              ) : (
                <p>Train a model to visualize the most influential features.</p>
              )}
            </div>
          </div>

          <div className="panel" id="reports" aria-busy={isGeneratingReport || isGeneratingModelReport}>
            <div className="panel-header">
              <h3>Model &amp; operations reports</h3>
            </div>
            <div className="metric-stack">
              <button
                type="button"
                className="secondary-button"
                disabled={isGeneratingModelReport || !latestDatasetExperiment}
                onClick={() => void generateModelReport()}
              >
                {isGeneratingModelReport
                  ? 'Generating model report...'
                  : modelReport ? 'Regenerate model report' : 'Generate model report'}
              </button>
              {modelReport ? (
                <>
                  <div className="metric-row">
                    <span>Latest model</span>
                    <strong>{modelReport.summary.algorithm.replace(/_/g, ' ')}</strong>
                  </div>
                  <div className="metric-row">
                    <span>Task / status</span>
                    <strong>{modelReport.summary.task_type.replace(/_/g, ' ')} · {modelReport.summary.status.replace(/_/g, ' ')}</strong>
                  </div>
                  <a href={apiUrl(modelReport.report_path)} target="_blank" rel="noreferrer" className="report-link">
                    Open model report · experiment #{modelReport.experiment_id}
                  </a>
                </>
              ) : (
                <p>
                  {latestDatasetExperiment
                    ? `Generate a report for the latest ${latestDatasetExperiment.task_type.replace(/_/g, ' ')} model.`
                    : 'Train a model on this dataset to create a model report.'}
                </p>
              )}
              {modelReportError && <p className="report-error" role="alert">{modelReportError}</p>}
              <button
                type="button"
                className="secondary-button"
                disabled={isGeneratingReport}
                onClick={() => void generateReport()}
              >
                {isGeneratingReport ? 'Generating report...' : 'Generate operations report'}
              </button>
              {report ? (
                <>
                  <div className="metric-row">
                    <span>Best model</span>
                    <strong>{report.summary?.best_model ?? 'n/a'}</strong>
                  </div>
                  <div className="metric-row">
                    <span>Top feature</span>
                    <strong>{report.summary?.top_feature ?? 'n/a'}</strong>
                  </div>
                  <div className="metric-row">
                    <span>Observed failure prevalence</span>
                    <strong>{report.summary?.observed_failure_prevalence_percent.toFixed(2) ?? 'n/a'}%</strong>
                  </div>
                  <a href={apiUrl(report.report_path)} target="_blank" rel="noreferrer" className="report-link">
                    Open generated report
                  </a>
                </>
              ) : isGeneratingReport ? (
                <p className="report-progress" role="status">
                  Generating the report and comparing models. This can take longer for large datasets.
                </p>
              ) : reportError ? (
                <p className="report-error" role="alert">{reportError}</p>
              ) : (
                <p>Generate a fresh operations summary for the selected dataset.</p>
              )}
            </div>
          </div>
        </section>

        <section className="content-grid lower-grid" id="prediction">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>Failure-risk snapshot</h3>
                <p className="panel-subtitle">
                  This predicts risk for the entered conditions, not time to failure. For future remaining-life estimates,
                  train RUL regression on run-to-failure data and select a separate partial-history dataset.
                </p>
              </div>
            </div>
            <div className="prediction-grid">
              {canPredict && Object.entries(predictionValues).map(([key, value]) => (
                <label key={key}>
                  {key}
                  {selectedPreprocessing?.categorical_options[key]?.length ? (
                    <select
                      value={String(value)}
                      onChange={(e) => setPrediction((prev) => ({ ...prev, [key]: e.target.value }))}
                    >
                      {selectedPreprocessing.categorical_options[key].map((option) => (
                        <option value={option} key={option}>{option}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type={key in (selectedPreprocessing?.numeric_summary ?? {}) ? 'number' : 'text'}
                      value={value}
                      onChange={(e) => setPrediction((prev) => ({
                        ...prev,
                        [key]: e.target.type === 'number' ? Number(e.target.value) : e.target.value,
                      }))}
                    />
                  )}
                </label>
              ))}
              {!canPredict && (
                <p className="empty-experiments">
                  Select a labeled dataset and a model trained on it to prepare prediction inputs.
                </p>
              )}
              <button type="button" className="primary-button wide-button" disabled={!canPredict} onClick={handlePredict}>
                Predict failure risk
              </button>
            </div>
            {predictionResult && (
              <div className="prediction-result">
                <p>
                  Predicted class: <strong>{String(predictionResult.predicted_class)}</strong>
                </p>
                <p>
                  Failure probability:{' '}
                  <strong>
                    {predictionResult.failure_probability != null
                      ? Number(predictionResult.failure_probability).toFixed(3)
                      : 'Not available'}
                  </strong>
                </p>
                <p>
                  Model used: <strong>{String(predictionResult.model_used)}</strong>
                </p>
                <p>
                  Risk category: <strong>{String(predictionResult.risk_category)}</strong>
                </p>
                <p className="model-safety-note">
                  {String(predictionResult.recommendation)} Model output is advisory and not a certified safety determination.
                </p>
              </div>
            )}
            {predictions.some((item) => item.dataset_id === selectedDatasetId) && (
              <div className="prediction-history">
                <h4>Recent prediction history</h4>
                {predictions.filter((item) => item.dataset_id === selectedDatasetId).slice(0, 5).map((item) => (
                  <div className="metric-row" key={item.id}>
                    <span>{new Date(item.created_at).toLocaleString()}</span>
                    <strong>
                      {item.predicted_class === 1 ? 'Failure risk' : 'No failure'} ·{' '}
                      {item.failure_probability == null ? 'n/a' : `${(item.failure_probability * 100).toFixed(1)}%`}
                      {item.risk_category && ` · ${item.risk_category}`}
                    </strong>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <h3>Recent activity</h3>
            </div>
            <ul className="activity-list">
              {overview?.recent_activity?.length ? (
                overview.recent_activity.map((item) => (
                  <li key={`${item.title}-${item.detail}`}>
                    <strong>{item.title}</strong>
                    <span>{item.detail}</span>
                    <small>{item.time}</small>
                  </li>
                ))
              ) : (
                <li>No recent activity.</li>
              )}
            </ul>
          </div>
        </section>
      </main>
    </div>
  )
}

function App() {
  return window.location.pathname.replace(/\/+$/, '') === '/live-monitoring'
    ? <LiveMonitoringPage />
    : <OperationsDashboard />
}

export default App
