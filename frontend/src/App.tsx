import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent } from 'react'
import './App.css'
import { apiFetch, fetchJson, newTrainingJobId } from './api'
import LiveMonitoringPage from './LiveMonitoringPage'
import RecordsPage from './RecordsPage'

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

type MappingRecommendation = {
  task: 'rul' | 'classification' | 'future_failure'
  recommended_algorithm: string
  recommended: {
    column_roles: Record<string, string>
    asset_column: string | null
    time_column: string | null
    target_column: string | null
    rul_unit: string | null
    positive_class: string | null
    negative_class: string | null
    horizon: number | null
    horizon_unit: string | null
    feature_columns: string[]
  }
  validation: {
    ready: boolean
    requires_confirmation: boolean
    missing: string[]
    warnings: string[]
  }
}

type UploadOutcome = {
  filename: string
  accepted: boolean
  message: string
  fileSizeBytes?: number
  dataset?: DatasetInfo
}

type UploadRelationship = {
  files: string[]
  relationship: string
  shared_columns: string[]
  overlap_count: number
  overlap_ratio: number
  confidence: number
  status: 'suggested_not_joined' | 'ambiguous'
  reason: string
}

type DatasetColumnProfile = {
  name: string
  data_type: string
  missing_count: number
  missing_percent: number
  distinct_count: number
  numeric_coverage: number
  unit: string | null
  statistics: { min: number; max: number; mean: number } | null
  observed_classes: string[]
  suggested_role: string
  confidence: number
  evidence: string
}

type DatasetCapabilityAssessment = {
  status: string
  missing_requirements: string[]
  target_column?: string | null
  positive_class?: string | null
  negative_class?: string | null
  prediction_scope?: string
  sensor_columns?: string[]
  unit?: string | null
}

type DatasetUnderstanding = {
  source_format: string | null
  dataset: {
    id: number
    name: string
    row_count: number
    column_count: number
    missing_value_count: number
    duplicate_record_count: number
    task_type: string
    validation_status: string
    target_column: string | null
    capabilities: string[]
    rul_schema: DatasetInfo['rul_schema']
  }
  columns: DatasetColumnProfile[]
  column_roles: Record<string, string>
  detected: {
    machine_type_column: string | null
    machine_type_values: string[]
    machine_identifier: string | null
    timestamp: string | null
    failure_target: string | null
    rul_target: string | null
    sensor_columns: string[]
    operating_condition_columns: string[]
    capacity_columns: string[]
    units: Record<string, string>
  }
  capacity: {
    status: string
    columns: string[]
    thresholds_applied: boolean
  }
  capabilities: {
    failure_prediction: DatasetCapabilityAssessment & { target_candidates?: string[] }
    rul_prediction: DatasetCapabilityAssessment
    time_series_forecasting: DatasetCapabilityAssessment & { interval: { median_step?: number | null; regular?: boolean } }
    anomaly_detection: DatasetCapabilityAssessment & { limitation: string }
  }
  missing_information: string[]
  relationships: UploadRelationship[]
  configuration_status: string
  rul_unit?: string | null
}

const COLUMN_ROLE_OPTIONS = [
  ['failure_label', 'Failure label'],
  ['rul_target', 'RUL target'],
  ['machine_identifier', 'Machine identifier'],
  ['timestamp', 'Timestamp / cycle'],
  ['sensor', 'Sensor measurement'],
  ['operating_condition', 'Operating condition'],
  ['machine_type', 'Machine type / model'],
  ['capacity', 'Capacity / specification'],
  ['metadata', 'Unclassified metadata'],
  ['exclude', 'Exclude from modelling'],
] as const

type ModelMetric = number | number[][]

type FeatureEngineeringMode = 'baseline' | 'ai4i_engineered_v1'

const AI4I_FEATURE_COLUMNS = [
  'Type',
  'Air temperature',
  'Process temperature',
  'Rotational speed',
  'Torque',
  'Tool wear',
]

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

type Experiment = {
  id: number
  dataset_id: number
  algorithm: string
  task_type: string
  status: string
  created_at: string
  parameters?: Record<string, unknown>
  metrics: Record<string, number>
}

type RulStatus = {
  status: string
  available: boolean
  message: string
  reason: string
  estimate?: number | null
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

type DegradationRul = {
  available: boolean
  estimate: number | null
  unit: string
  method: string
  reason?: string | null
  lower_estimate?: number | null
  upper_estimate?: number | null
}

type StreamingSchedulerStatus = {
  machines: Record<string, {
    last_prediction?: {
      health?: {
        rul?: DegradationRul
      }
    } | null
  }>
}

type LiveDegradationEstimate = {
  machineId: string
  estimate: number
  unit: string
}

type RulTrainingResult = {
  dataset_id: number
  experiment_id: number
  algorithm: string
  status: string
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

type RulHistoricalTailResult = {
  experiment_id: number
  training_dataset_id: number
  dataset_id: number
  dataset_name: string
  algorithm: string
  unit: string
  prediction_count: number
  median_estimate: number
  predictions: Array<{
    asset_id: string
    current_time: string | number
    estimate: number
  }>
  estimate_source: 'historical_dataset_tail'
  evaluation_scope: 'held_out_test_assets'
  current_machine_estimate: false
  advisory: boolean
}

type FutureFailureRiskSummary = {
  dataset_id: number
  experiment_id: number
  horizon: number
  horizon_unit: string
  median_probability: number
  average_probability: number
  minimum_probability: number
  maximum_probability: number
  prediction_count: number
  predictions: Array<{
    asset_id: string
    current_time: string | number
    probability: number
  }>
  advisory: boolean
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
  matchingForecastDatasetIds: number[] = [],
): DatasetInfo[] {
  if (!showOnlyUploaded) return datasets

  const defaultDatasetId = getDefaultDatasetId(datasets)
  const latestIds = latestUploadDatasetIds?.length ? new Set(latestUploadDatasetIds) : null
  const forecastIds = new Set(matchingForecastDatasetIds)
  return datasets.filter((dataset) => (
    dataset.id === defaultDatasetId
    || (latestIds
      ? latestIds.has(dataset.id) || forecastIds.has(dataset.id)
      : dataset.source === 'uploaded')
  ))
}

function getInitialDatasetId(
  datasets: DatasetInfo[],
  preferredForecastDatasetIds: number[],
  recentUploadIds: number[] | null,
): number | null {
  for (const datasetId of preferredForecastDatasetIds) {
    if (datasets.some((dataset) => dataset.id === datasetId)) return datasetId
  }
  for (const datasetId of [...(recentUploadIds ?? [])].reverse()) {
    if (datasets.some((dataset) => dataset.id === datasetId)) return datasetId
  }
  return getDefaultDatasetId(datasets) ?? datasets[0]?.id ?? null
}

function getRulDerivedForecastDatasetIds(
  datasets: DatasetInfo[],
  experiments: Experiment[],
): number[] {
  const forecastDatasetIds = new Set(
    experiments
      .filter((experiment) => (
        experiment.task_type === 'future_failure_forecast'
        && experiment.status === 'completed'
        && Boolean(experiment.parameters?.rul_target_column)
      ))
      .map((experiment) => experiment.dataset_id),
  )

  return datasets
    .filter((dataset) => (
      dataset.source === 'uploaded'
      && forecastDatasetIds.has(dataset.id)
      && Boolean(dataset.rul_schema?.target_column)
      && Boolean(dataset.target_column)
    ))
    .map((dataset) => dataset.id)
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
  const datasetPickerOptionIndexes = datasets.reduce<number[]>((indexes, dataset, index) => {
    if (dataset.id !== 53) indexes.push(index)
    return indexes
  }, [])
  const [preprocessing, setPreprocessing] = useState<PreprocessingSummary | null>(null)
  const [datasetUnderstanding, setDatasetUnderstanding] = useState<DatasetUnderstanding | null>(null)
  const [datasetUnderstandingLoading, setDatasetUnderstandingLoading] = useState(false)
  const [datasetUnderstandingError, setDatasetUnderstandingError] = useState<string | null>(null)
  const [datasetColumnRoles, setDatasetColumnRoles] = useState<Record<string, string>>({})
  const [positiveClass, setPositiveClass] = useState('')
  const [negativeClass, setNegativeClass] = useState('')
  const [rulUnit, setRulUnit] = useState('')
  const [mappingRecommendation, setMappingRecommendation] = useState<MappingRecommendation | null>(null)
  const mappingRecommendationAppliedFor = useRef<number | null>(null)
  const [savingDatasetConfiguration, setSavingDatasetConfiguration] = useState(false)
  const [datasetConfigurationStatus, setDatasetConfigurationStatus] = useState<string | null>(null)
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [rulStatus, setRulStatus] = useState<RulStatus | null>(null)
  const [degradationRulEstimates, setDegradationRulEstimates] = useState<LiveDegradationEstimate[]>([])
  const [degradationRulError, setDegradationRulError] = useState<string | null>(null)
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
  const [rulHistoricalTail, setRulHistoricalTail] = useState<RulHistoricalTailResult | null>(null)
  const [rulHistoricalTailError, setRulHistoricalTailError] = useState<string | null>(null)
  const [rulHistoricalTailLoading, setRulHistoricalTailLoading] = useState(false)
  const [rulHistoricalTailRetry, setRulHistoricalTailRetry] = useState(0)
  const [futureFailureRisk, setFutureFailureRisk] = useState<FutureFailureRiskSummary | null>(null)
  const [futureFailureRiskError, setFutureFailureRiskError] = useState<string | null>(null)
  const safetyStatusRequestId = useRef(0)
  const [rulConfigurations, setRulConfigurations] = useState<Record<number, Partial<RulConfiguration>>>({})
  const [rulAlgorithm, setRulAlgorithm] = useState('random_forest_regressor')
  const [selectedAlgorithm, setSelectedAlgorithm] = useState('logistic_regression')
  const [selectedFeatureSet, setSelectedFeatureSet] = useState<FeatureEngineeringMode>('baseline')
  const [activeSection, setActiveSection] = useState('overview')
  const [trainingStatus, setTrainingStatus] = useState('Ready for a new run.')
  const [uploading, setUploading] = useState(false)
  const [ejectingDataset, setEjectingDataset] = useState(false)
  const [uploadDropActive, setUploadDropActive] = useState(false)
  const [uploadDialog, setUploadDialog] = useState<{
    phase: 'scanning' | 'results'
    files: File[]
    results?: UploadOutcome[]
  } | null>(null)

  const datasetQuery = selectedDatasetId ? `?dataset_id=${selectedDatasetId}` : ''
  const featureSetDataset = datasets.find((dataset) => dataset.id === selectedDatasetId)
  const supportsAi4iFeatureEngineering = Boolean(
    selectedDatasetId !== null
      && featureSetDataset?.task_type === 'classification'
      && featureSetDataset.target_column === 'Machine failure'
      && preprocessing?.dataset_id === selectedDatasetId
      && preprocessing.feature_columns.length === AI4I_FEATURE_COLUMNS.length
      && AI4I_FEATURE_COLUMNS.every((column) => preprocessing.feature_columns.includes(column)),
  )
  const requestedFeatureSet = supportsAi4iFeatureEngineering ? selectedFeatureSet : 'baseline'

  const loadOverview = useCallback(async () => {
    const data = await fetchJson<Overview>(`/api/overview${datasetQuery}`)
    setOverview(data)
  }, [datasetQuery])

  const loadPreprocessing = useCallback(async () => {
    const data = await fetchJson<PreprocessingSummary>(`/api/preprocessing${datasetQuery}`)
    setPreprocessing(data)
  }, [datasetQuery])

  const loadSafetyStatus = useCallback(async () => {
    const requestId = ++safetyStatusRequestId.current
    const [rulResult, riskResult] = await Promise.allSettled([
      fetchJson<RulStatus>(`/api/rul/status${datasetQuery}`),
      selectedDatasetId
        ? fetchJson<FutureFailureRiskSummary>(
          `/api/datasets/${selectedDatasetId}/future-failure-risk?horizon=30&horizon_unit=cycles`,
        )
        : Promise.resolve(null),
    ])
    if (requestId !== safetyStatusRequestId.current) return
    setRulStatus(rulResult.status === 'fulfilled' ? rulResult.value : null)
    if (riskResult.status === 'fulfilled') {
      setFutureFailureRisk(riskResult.value)
      setFutureFailureRiskError(null)
    } else {
      setFutureFailureRisk(null)
      setFutureFailureRiskError(
        riskResult.reason instanceof Error
          ? riskResult.reason.message
          : 'Could not load future failure risk for the selected dataset.',
      )
    }
  }, [datasetQuery, selectedDatasetId])

  useEffect(() => {
    let cancelled = false
    Promise.all([
      fetchJson<DatasetInfo[]>('/api/datasets'),
      fetchJson<Experiment[]>('/api/experiments'),
    ])
      .then(([availableDatasets, history]) => {
        if (cancelled) return
        const rulDerivedForecastDatasetIds = getRulDerivedForecastDatasetIds(
          availableDatasets,
          history,
        )
        const visibleDatasets = getVisibleDatasets(
          availableDatasets,
          showOnlyUploadedDatasets,
          latestUploadDatasetIds,
          rulDerivedForecastDatasetIds,
        )
        setDatasets(visibleDatasets)
        const initialDatasetId = getInitialDatasetId(
          visibleDatasets,
          rulDerivedForecastDatasetIds,
          latestUploadDatasetIds,
        )
        setSelectedDatasetId(initialDatasetId)
        setExperiments(history)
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
        await Promise.all([loadOverview(), loadPreprocessing(), loadSafetyStatus()])
      } catch (error) {
        setTrainingStatus(error instanceof Error ? error.message : 'Could not load selected dataset.')
      }
    }
    void refreshDataset()
  }, [selectedDatasetId, loadOverview, loadPreprocessing, loadSafetyStatus])

  useEffect(() => {
    if (
      !rulStatus?.available
      || !rulStatus.experiment_id
      || rulStatus.dataset_id !== selectedDatasetId
    ) {
      return
    }

    let cancelled = false
    const calculateHistoricalTail = async () => {
      setRulHistoricalTail(null)
      setRulHistoricalTailError(null)
      setRulHistoricalTailLoading(true)
      try {
        const response = await apiFetch('/api/rul/predict/dataset-tail', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset_id: rulStatus.dataset_id,
            experiment_id: rulStatus.experiment_id,
          }),
        })
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Historical RUL estimate failed.')
        if (!cancelled) setRulHistoricalTail(result as RulHistoricalTailResult)
      } catch (error) {
        if (!cancelled) {
          setRulHistoricalTailError(
            error instanceof Error ? error.message : 'Historical RUL estimate failed.',
          )
        }
      } finally {
        if (!cancelled) setRulHistoricalTailLoading(false)
      }
    }
    void calculateHistoricalTail()
    return () => {
      cancelled = true
    }
  }, [
    selectedDatasetId,
    rulStatus?.available,
    rulStatus?.dataset_id,
    rulStatus?.experiment_id,
    rulHistoricalTailRetry,
  ])

  useEffect(() => {
    let cancelled = false
    let loading = false
    const refreshDegradationRul = async () => {
      if (loading) return
      loading = true
      try {
        const status = await fetchJson<StreamingSchedulerStatus>('/api/streaming/prediction-scheduler')
        const estimates = Object.entries(status.machines).flatMap(([machineId, machine]) => {
          const rul = machine.last_prediction?.health?.rul
          return (
            rul?.available
            && rul.method === 'linear_health_degradation'
            && typeof rul.estimate === 'number'
            && Number.isFinite(rul.estimate)
          )
            ? [{ machineId, estimate: rul.estimate, unit: rul.unit }]
            : []
        })
        if (!cancelled) {
          setDegradationRulEstimates(estimates)
          setDegradationRulError(null)
        }
      } catch (error) {
        if (!cancelled) {
          setDegradationRulEstimates([])
          setDegradationRulError(
            error instanceof Error ? error.message : 'Could not load live degradation estimates.',
          )
        }
      } finally {
        loading = false
      }
    }
    void refreshDegradationRul()
    const intervalId = window.setInterval(() => void refreshDegradationRul(), 5000)
    return () => {
      cancelled = true
      window.clearInterval(intervalId)
    }
  }, [])

  useEffect(() => {
    if (selectedDatasetId === null) return
    let cancelled = false
    const refreshDatasetUnderstanding = async () => {
      setDatasetUnderstandingLoading(true)
      setDatasetUnderstandingError(null)
      setDatasetConfigurationStatus(null)
      try {
        const profile = await fetchJson<DatasetUnderstanding>(
          `/api/datasets/${selectedDatasetId}/analysis`,
        )
        if (cancelled) return
        setDatasetUnderstanding(profile)
        setDatasetColumnRoles(profile.column_roles)
        setPositiveClass(profile.capabilities.failure_prediction.positive_class ?? '')
        setNegativeClass(profile.capabilities.failure_prediction.negative_class ?? '')
        setRulUnit(profile.rul_unit ?? '')
      } catch (error) {
        if (!cancelled) {
          setDatasetUnderstandingError(error instanceof Error ? error.message : 'Dataset analysis failed.')
        }
      } finally {
        if (!cancelled) setDatasetUnderstandingLoading(false)
      }
    }
    void refreshDatasetUnderstanding()
    return () => {
      cancelled = true
    }
  }, [selectedDatasetId])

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
    const activeIndex = datasetPickerOptionIndexes.includes(selectedIndex)
      ? selectedIndex
      : datasetPickerOptionIndexes[0] ?? -1
    setActiveDatasetOptionIndex(activeIndex)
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
      const dataset = datasetPickerOptionIndexes.includes(activeDatasetOptionIndex)
        ? datasets[activeDatasetOptionIndex]
        : undefined
      if (dataset) selectDatasetFromPicker(dataset.id)
      return
    }

    let nextIndex: number | null = null
    const activePosition = datasetPickerOptionIndexes.indexOf(activeDatasetOptionIndex)
    if (event.key === 'ArrowDown') {
      nextIndex = datasetPickerOptionIndexes[Math.min(activePosition + 1, datasetPickerOptionIndexes.length - 1)] ?? null
    }
    if (event.key === 'ArrowUp') {
      nextIndex = datasetPickerOptionIndexes[Math.max(activePosition - 1, 0)] ?? null
    }
    if (event.key === 'Home') nextIndex = datasetPickerOptionIndexes[0] ?? null
    if (event.key === 'End') nextIndex = datasetPickerOptionIndexes.at(-1) ?? null

    if (nextIndex !== null) {
      event.preventDefault()
      setActiveDatasetOptionIndex(nextIndex)
    }
  }

  const handleSelectDataset = (datasetId: number) => {
    safetyStatusRequestId.current += 1
    setSelectedDatasetId(datasetId)
    setRulStatus(null)
    setFutureFailureRisk(null)
    setFutureFailureRiskError(null)
    setRulTrainingResult(null)
    setRulFeatureValues({})
    setRulPredictionResult(null)
    setRulTrainingError(null)
    setRulPredictionError(null)
    setRulPredictionDatasetId(null)
    setRulDatasetPrediction(null)
    setRulDatasetPredictionError(null)
    setRulHistoricalTail(null)
    setRulHistoricalTailError(null)
    setRulHistoricalTailLoading(false)
  }

  const handleEjectDataset = async () => {
    const defaultDatasetId = getDefaultDatasetId(datasets)
    const activeDataset = datasets.find((dataset) => dataset.id === selectedDatasetId)
    if (defaultDatasetId === null) {
      setTrainingStatus('Cannot remove the active dataset because Default.csv is unavailable.')
      return
    }
    if (
      !activeDataset
      || activeDataset.source !== 'uploaded'
      || activeDataset.id === defaultDatasetId
      || uploading
      || ejectingDataset
      || rulTraining
      || trainingStatus === 'Training model in progress...'
    ) return
    if (!window.confirm(
      `Permanently remove "${activeDataset.name}" from the project? Its uploaded file will be deleted, but its training history and model artifacts will be retained.`,
    )) return

    setEjectingDataset(true)
    setDatasetPickerOpen(false)
    try {
      const response = await apiFetch(`/api/datasets/${activeDataset.id}`, { method: 'DELETE' })
      const body = await response.json() as { detail?: string }
      if (!response.ok) {
        throw new Error(body.detail ?? `Could not remove the dataset (${response.status}).`)
      }

      const remainingDatasets = datasets.filter((dataset) => dataset.id !== activeDataset.id)
      setDatasets(remainingDatasets)
      handleSelectDataset(defaultDatasetId)

      const latestIds = (latestUploadDatasetIds ?? []).filter((id) => id !== activeDataset.id)
      const retainedLatestIds = latestIds.length ? latestIds : null
      setLatestUploadDatasetIds(retainedLatestIds)
      try {
        if (retainedLatestIds) {
          window.localStorage.setItem('ml-platform-latest-upload-ids', JSON.stringify(retainedLatestIds))
        } else {
          window.localStorage.removeItem('ml-platform-latest-upload-ids')
        }
      } catch (error) {
        const detail = error instanceof Error ? error.message : 'browser storage is unavailable'
        setTrainingStatus(`Removed ${activeDataset.name} and preserved its history, but could not update saved upload filters: ${detail}`)
        return
      }
      setTrainingStatus(`Removed ${activeDataset.name}. Its training history and model artifacts were retained.`)
    } catch (error) {
      setTrainingStatus(error instanceof Error ? error.message : 'Could not remove the selected dataset.')
    } finally {
      setEjectingDataset(false)
    }
  }

  const handleUploadFiles = async (files: File[]) => {
    if (!files.length || uploading || ejectingDataset) return
    setUploading(true)
    const results: UploadOutcome[] = []
    try {
      setUploadDialog({ phase: 'scanning', files })
      for (const file of files) {
        if (!/\.(csv|txt|zip)$/i.test(file.name)) {
          results.push({
            filename: file.name,
            accepted: false,
            message: 'Only CSV, TXT, and ZIP files are supported.',
            fileSizeBytes: file.size,
          })
          continue
        }

        try {
          const formData = new FormData()
          formData.append('file', file)
          const response = await apiFetch('/api/datasets/upload', {
            method: 'POST',
            body: formData,
          })
          const body = await response.json() as {
            detail?: string
            id?: number
            name?: string
            source?: string
            row_count?: number
            feature_count?: number
            target_column?: string | null
            task_type?: string
            capabilities?: string[]
            validation_status?: string
            file_size_bytes?: number
            split_role?: string
            missing_value_count?: number
            duplicate_count?: number
            columns?: string[]
            datasets?: DatasetInfo[]
            rejected_files?: Array<{ filename: string; detail: string }>
          }
          if (!response.ok) {
            throw new Error(body.detail || `Upload failed (${response.status}).`)
          }
          const uploadedDatasets = body.datasets ?? (body.id ? [body as DatasetInfo] : [])
          const rejectedFiles = body.rejected_files ?? []
          if (uploadedDatasets.length === 0 && rejectedFiles.length === 0) {
            throw new Error('Upload succeeded without returning a dataset.')
          }
          results.push(...uploadedDatasets.map((dataset) => ({
            filename: dataset.name,
            accepted: true,
            message: [
              `${Number(dataset.row_count ?? 0).toLocaleString()} rows`,
              `${dataset.task_type ?? 'dataset'} analysis`,
              ...(Array.isArray(dataset.capabilities) ? dataset.capabilities.map((item) => item.replace(/_/g, ' ')) : []),
              `validation ${dataset.validation_status ?? 'complete'}`,
            ].join(' · '),
            fileSizeBytes: Number(dataset.file_size_bytes ?? file.size),
            dataset,
          })))
          results.push(...rejectedFiles.map((rejectedFile) => ({
            filename: rejectedFile.filename,
            accepted: false,
            message: rejectedFile.detail,
          })))
        } catch (error) {
          results.push({
            filename: file.name,
            accepted: false,
            message: error instanceof Error ? error.message : 'Upload failed.',
            fileSizeBytes: file.size,
          })
        }
      }

      setUploadDialog({ phase: 'results', files, results })
      const accepted = results.filter((result) => result.accepted && result.dataset)
      if (!accepted.length) {
        setTrainingStatus('No files passed upload validation. Check the rejection details.')
        return
      }

      const latestIds = accepted.flatMap((result) => result.dataset ? [result.dataset.id] : [])
      const lastAccepted = accepted[accepted.length - 1].dataset
      setShowOnlyUploadedDatasets(true)
      window.localStorage.setItem('ml-platform-show-uploads-only', 'true')
      setLatestUploadDatasetIds(latestIds)
      window.localStorage.setItem('ml-platform-latest-upload-ids', JSON.stringify(latestIds))
      try {
        const availableDatasets = await fetchJson<DatasetInfo[]>('/api/datasets')
        setDatasets(getVisibleDatasets(availableDatasets, true, latestIds))
        if (lastAccepted) handleSelectDataset(lastAccepted.id)
        const rejectedCount = results.filter((result) => !result.accepted).length
        setTrainingStatus(
          rejectedCount
            ? `Uploaded ${accepted.length} dataset file(s); ${rejectedCount} file(s) rejected.`
            : `Scanned ${accepted.length} dataset file(s). Review the detected configuration before training.`,
        )
      } catch (error) {
        setTrainingStatus(
          error instanceof Error
            ? `Uploaded ${accepted.length} dataset file(s), but could not refresh the dataset list: ${error.message}`
            : `Uploaded ${accepted.length} dataset file(s), but could not refresh the dataset list.`,
        )
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Upload processing failed.'
      setTrainingStatus(message)
      setUploadDialog({
        phase: 'results',
        files,
        results: results.length
          ? results
          : files.map((file) => ({
            filename: file.name,
            accepted: false,
            message,
            fileSizeBytes: file.size,
          })),
      })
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
    const droppedFiles = event.dataTransfer.items.length > 0
      ? collectDroppedFiles(event.dataTransfer.items)
      : Promise.resolve(Array.from(event.dataTransfer.files))
    void droppedFiles
      .then(handleUploadFiles)
      .catch((error) => {
        setTrainingStatus(
          error instanceof Error ? error.message : 'Could not read dropped dataset files.',
        )
      })
  }

  const handleSaveDatasetConfiguration = async () => {
    if (selectedDatasetId === null || !datasetUnderstanding) return
    setSavingDatasetConfiguration(true)
    setDatasetConfigurationStatus(null)
    setDatasetUnderstandingError(null)
    try {
      const response = await apiFetch(`/api/datasets/${selectedDatasetId}/configuration`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          column_roles: datasetColumnRoles,
          positive_class: positiveClass || null,
          negative_class: negativeClass || null,
          rul_unit: rulUnit || null,
        }),
      })
      const body = await response.json() as DatasetUnderstanding & { detail?: string }
      if (!response.ok) throw new Error(body.detail || `Configuration save failed (${response.status}).`)
      setDatasetUnderstanding(body)
      setDatasetColumnRoles(body.column_roles)
      setDatasets((current) => current.map((dataset) => dataset.id === selectedDatasetId
        ? {
          ...dataset,
          target_column: body.dataset.target_column,
          task_type: body.dataset.task_type,
          validation_status: body.dataset.validation_status,
          capabilities: body.dataset.capabilities,
          rul_schema: body.dataset.rul_schema,
        }
        : dataset))
      setDatasetConfigurationStatus(
        body.capabilities.failure_prediction.status === 'Ready'
          ? 'Configuration saved. Review the target scope, then use Train when ready.'
          : 'Configuration saved. Review the remaining requirements below before training.',
      )
      await Promise.all([loadOverview(), loadPreprocessing()])
    } catch (error) {
      setDatasetUnderstandingError(error instanceof Error ? error.message : 'Configuration save failed.')
    } finally {
      setSavingDatasetConfiguration(false)
    }
  }

  const handleTrain = async () => {
    setTrainingStatus('Training model in progress...')
    try {
      const response = await apiFetch('/api/train', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Idempotency-Key': newTrainingJobId(),
        },
        body: JSON.stringify({
          dataset_id: selectedDatasetId,
          algorithm: selectedAlgorithm,
          feature_set: requestedFeatureSet,
        }),
      })
      const result = await response.json() as {
        detail?: string
        algorithm: string
        feature_set: FeatureEngineeringMode
      }
      if (!response.ok) {
        throw new Error(result.detail || 'Training failed')
      }
      const featureSetLabel = result.feature_set === 'ai4i_engineered_v1'
        ? 'AI4I engineered features'
        : 'baseline features'
      setTrainingStatus(`Training complete with ${result.algorithm} using ${featureSetLabel}.`)
      await loadOverview()
      setExperiments(await fetchJson<Experiment[]>('/api/experiments'))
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
        headers: {
          'Content-Type': 'application/json',
          'Idempotency-Key': newTrainingJobId(),
        },
        body: JSON.stringify(schema),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'RUL training failed.')

      const trained = result as RulTrainingResult
      setRulTrainingResult(trained)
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
      try {
        const futureResult = await apiFetch('/api/failure-forecasts/train-from-rul', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Idempotency-Key': newTrainingJobId(),
          },
          body: JSON.stringify({
            dataset_id: selectedDatasetId,
            algorithm: 'logistic_regression',
            horizons: [30],
            horizon_unit: 'cycles',
            test_size: 0.25,
            random_state: 42,
          }),
        })
        const futureBody = await futureResult.json() as { detail?: string }
        if (!futureResult.ok) {
          throw new Error(futureBody.detail ?? 'Future failure forecast training failed.')
        }
        const risk = await fetchJson<FutureFailureRiskSummary>(
          `/api/datasets/${selectedDatasetId}/future-failure-risk?horizon=30&horizon_unit=cycles`,
        )
        setFutureFailureRisk(risk)
        setFutureFailureRiskError(null)
      } catch (futureError) {
        setRulTrainingError(
          futureError instanceof Error
            ? futureError.message
            : 'Future failure probability could not be evaluated.',
        )
      }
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
  const hasLatestModelMetrics = Boolean(
    overview?.latest_model
    && (performanceMetrics.length > 0 || confusionCells.length === 4),
  )
  const defaultDatasetId = getDefaultDatasetId(datasets)
  const selectedDataset = datasets.find((dataset) => dataset.id === selectedDatasetId)
  const applyMappingRecommendation = useCallback(
    (recommendation: MappingRecommendation) => {
      if (selectedDatasetId === null) return
      const recommended = recommendation.recommended
      setDatasetColumnRoles(recommended.column_roles)
      setRulUnit(recommended.rul_unit ?? '')
      if (recommendation.task === 'rul') {
        setRulConfigurations((current) => ({
          ...current,
          [selectedDatasetId]: {
            assetColumn: recommended.asset_column ?? '',
            timeColumn: recommended.time_column ?? '',
            targetSource: 'target',
            targetColumn: recommended.target_column ?? '',
            failureTimeColumn: '',
            targetUnit: recommended.rul_unit ?? 'hours',
          },
        }))
        setRulAlgorithm(recommendation.recommended_algorithm)
      } else {
        setPositiveClass(recommended.positive_class ?? '')
        setNegativeClass(recommended.negative_class ?? '')
        setSelectedAlgorithm(recommendation.recommended_algorithm)
      }
    },
    [selectedDatasetId],
  )

  useEffect(() => {
    if (
      selectedDatasetId === null
      || datasetUnderstanding?.dataset.id !== selectedDatasetId
      || mappingRecommendationAppliedFor.current === selectedDatasetId
    ) return

    const task = selectedDataset?.task_type === 'rul_candidate'
      || selectedDataset?.capabilities.includes('rul_data_candidate')
      || (selectedDataset?.columns ?? []).some((column) => /rul|remaining.?useful.?life/i.test(column))
      ? 'rul'
      : /within|next/.test(selectedDataset?.target_column ?? '')
        ? 'future_failure'
        : 'classification'

    let active = true
    fetchJson<MappingRecommendation>(
      `/api/datasets/${selectedDatasetId}/mapping-recommendation?task=${task}`,
    )
      .then((recommendation) => {
        if (!active) return
        mappingRecommendationAppliedFor.current = selectedDatasetId
        setMappingRecommendation(recommendation)
        applyMappingRecommendation(recommendation)
      })
      .catch((error) => {
        if (!active) return
        setMappingRecommendation(null)
        setDatasetConfigurationStatus(
          error instanceof Error
            ? `Automatic mapping unavailable: ${error.message}`
            : 'Automatic mapping unavailable.',
        )
      })
    return () => {
      active = false
    }
  }, [
    selectedDatasetId,
    selectedDataset?.task_type,
    selectedDataset?.capabilities,
    selectedDataset?.columns,
    selectedDataset?.target_column,
    datasetUnderstanding?.dataset.id,
    applyMappingRecommendation,
  ])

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
    && selectedDataset?.source === 'uploaded'
    && selectedDatasetId !== defaultDatasetId
    && !uploading
    && !ejectingDataset
    && !rulTraining
    && trainingStatus !== 'Training model in progress...'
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
      && !dataset.rul_schema?.target_column
      && dataset.rul_schema?.target_strategy !== 'run_to_failure_endpoints'
    ))
    : []
  const futurePredictionDatasetId = futurePredictionDatasets.some(
    (dataset) => dataset.id === rulPredictionDatasetId,
  )
    ? rulPredictionDatasetId
    : futurePredictionDatasets[0]?.id ?? null
  const degradationRulUnit = degradationRulEstimates[0]?.unit ?? 'hours'
  const liveDegradationRulMedian = getMedian(
    degradationRulEstimates
      .filter((estimate) => estimate.unit === degradationRulUnit)
      .map((estimate) => estimate.estimate),
  )
  const activeRulForecast = rulStatus?.available
    && rulStatus.dataset_id === selectedDatasetId
    && rulDatasetPrediction !== null
    && rulDatasetPrediction.training_dataset_id === rulStatus.dataset_id
    && rulDatasetPrediction.experiment_id === rulStatus.experiment_id
    && rulDatasetPrediction.dataset_id === futurePredictionDatasetId
    ? rulDatasetPrediction
    : null
  const activeRulHistoricalTail = rulStatus?.available
    && rulStatus.dataset_id === selectedDatasetId
    && rulHistoricalTail !== null
    && rulHistoricalTail.training_dataset_id === rulStatus.dataset_id
    && rulHistoricalTail.experiment_id === rulStatus.experiment_id
    ? rulHistoricalTail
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
  const latestDatasetExperiment = experiments
    .filter((experiment) => experiment.dataset_id === selectedDatasetId
      && experiment.task_type === 'classification'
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
  const selectedDatasetUnderstanding = datasetUnderstanding?.dataset.id === selectedDatasetId
    ? datasetUnderstanding
    : null
  const mappedFailureTarget = Object.entries(datasetColumnRoles)
    .find(([, role]) => role === 'failure_label')?.[0]
  const failureClassOptions = selectedDatasetUnderstanding?.columns
    .find((column) => column.name === mappedFailureTarget)?.observed_classes ?? []
  const acceptedUploadCount = uploadDialog?.results?.filter((result) => result.accepted).length ?? 0

  return (
    <div className="app-shell">
      {uploadDialog && (
        <div className="upload-scan-backdrop">
          <section className="upload-scan-dialog" role="dialog" aria-modal="true" aria-labelledby="upload-scan-title">
            <p className="eyebrow">Dataset validation</p>
            <h2 id="upload-scan-title">
              {uploadDialog.phase === 'scanning'
                ? `Scanning ${uploadDialog.files.length} file${uploadDialog.files.length === 1 ? '' : 's'} – Please Wait...`
                : uploadDialog.results?.every((result) => result.accepted)
                  ? `${acceptedUploadCount} dataset${acceptedUploadCount === 1 ? '' : 's'} accepted and validated`
                  : uploadDialog.results?.some((result) => result.accepted)
                    ? 'Dataset Scan Complete'
                    : 'No Files Accepted – Check Compatibility'}
            </h2>
            {uploadDialog.phase === 'scanning' ? (
              <>
                <p>Profiling the selected structured files and checking their supported tasks.</p>
                <div className="upload-progress-track" role="progressbar" aria-label="Scanning selected files">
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
            ['Records', 'records'],
            ['Dataset Understanding', 'dataset-understanding'],
            ['Dataset Explorer', 'dataset-explorer'],
            ['Preprocessing', 'preprocessing'],
            ['Model Lab', 'model-lab'],
          ].map(([label, sectionId]) => (
            sectionId === 'live-monitoring' || sectionId === 'records'
              ? (
                <a
                  key={sectionId}
                  className="nav-item"
                  href={sectionId === 'records' ? '/records' : '/live-monitoring'}
                >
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
                      disabled={ejectingDataset}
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
                        aria-activedescendant={datasetPickerOptionIndexes.includes(activeDatasetOptionIndex)
                          ? `active-dataset-option-${datasets[activeDatasetOptionIndex].id}`
                          : undefined}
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
                    disabled={!canEjectDataset}
                    title={defaultDatasetId === null
                      ? 'Default.csv must be available before removing an uploaded dataset.'
                      : selectedDatasetId === defaultDatasetId
                        ? 'The built-in Default.csv dataset cannot be removed.'
                        : selectedDataset?.source !== 'uploaded'
                          ? 'Only uploaded datasets can be permanently removed.'
                          : 'Delete the uploaded file and retain its training history and model artifacts.'}
                    aria-label="Permanently remove the active uploaded dataset and preserve its training history"
                    onClick={() => void handleEjectDataset()}
                  >
                    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <path d="M4.5 7h15M9 7V4.5h6V7m2 0-.8 12H7.8L7 7m3.3 3v5.5m3.4-5.5v5.5" />
                    </svg>
                    <span>{ejectingDataset ? 'Removing…' : 'Remove'}</span>
                  </button>
                </div>
              </div>
              <button
                type="button"
                className="primary-button"
                disabled={ejectingDataset || (isRulDataset ? !canTrainRul || rulTraining : !canTrain)}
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
                accept=".csv,.txt,.zip,text/csv,text/plain,application/zip,application/x-zip-compressed"
                multiple
                aria-label="Choose CSV, TXT, or ZIP datasets to upload"
                disabled={uploading || ejectingDataset}
                onChange={handleUpload}
              />
              <span className="upload-dropzone-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none">
                <path d="M12 15V4m0 0 4 4m-4-4L8 8M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" />
              </svg>
              </span>
              <span className="upload-dropzone-label">
                <strong>{uploading ? 'Understanding datasets...' : 'Add dataset files'}</strong>
                <small>
                  <span className="upload-browse-prompt">Browse files</span>
                  <span aria-hidden="true"> or drop them here</span>
                </small>
                <span className="upload-format-tags" aria-hidden="true">
                  <span>CSV</span>
                  <span>TXT</span>
                  <span>ZIP</span>
                  <span className="upload-multiple-tag">MULTIPLE</span>
                </span>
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
              <span className={`quality-badge ${liveDegradationRulMedian !== null ? 'good' : ''}`}>
                {liveDegradationRulMedian !== null
                  ? 'Degradation estimate'
                  : activeRulHistoricalTail
                    ? 'Historical dataset estimate'
                    : 'Waiting for telemetry'}
              </span>
            </div>
            {liveDegradationRulMedian !== null ? (
              <div className="safety-rul-estimate" role="status" aria-live="polite">
                <span>Median degradation-based remaining life</span>
                <strong>
                  {liveDegradationRulMedian.toFixed(1)} <span>{degradationRulUnit}</span>
                </strong>
                <small>
                  Linear Health Index degradation extrapolation across {degradationRulEstimates.length} live machine(s).
                  Advisory estimate to the configured end-of-life threshold.
                </small>
              </div>
            ) : activeRulHistoricalTail ? (
              <div className="safety-rul-estimate" role="status" aria-live="polite">
                <span>Median historical model estimate at latest non-failure observation</span>
                <strong>
                  {activeRulHistoricalTail.median_estimate.toFixed(1)}{' '}
                  <span>{activeRulHistoricalTail.unit}</span>
                </strong>
                <small>
                  Predicted across {activeRulHistoricalTail.prediction_count} held-out assets from{' '}
                  {activeRulHistoricalTail.dataset_name}. This is a retrospective dataset estimate,
                  not the current remaining life of a live machine.
                </small>
              </div>
            ) : (
              <>
                <p>
                  {degradationRulError
                    ? 'Live degradation estimate could not be loaded.'
                    : 'A current remaining-life estimate is not available yet.'}
                </p>
                <small>
                  {degradationRulError
                    ?? 'The Health Index degradation model needs chronological live sensor history. RUL labels in a training CSV are not current-machine estimates. Start the simulator in Live Monitoring or connect a sensor feed to begin collecting that history.'}
                </small>
              </>
            )}
            {rulStatus?.available && (
              <div className="safety-rul-prompt">
                <p>
                  The validated regression model is separate from the live degradation estimate.
                  {rulHistoricalTailLoading && ' Calculating a held-out historical dataset estimate…'}
                </p>
                {rulHistoricalTailError && (
                  <p className="report-error" role="alert">{rulHistoricalTailError}</p>
                )}
                {rulHistoricalTailError && (
                  <button
                    type="button"
                    className="secondary-button"
                    disabled={rulHistoricalTailLoading}
                    onClick={() => setRulHistoricalTailRetry((retry) => retry + 1)}
                  >
                    Retry historical estimate
                  </button>
                )}
                {futurePredictionDatasetId !== null && (
                  <button
                    type="button"
                    className="secondary-button"
                    disabled={rulDatasetPredicting}
                    onClick={() => void handlePredictRulDataset(futurePredictionDatasetId)}
                  >
                    {rulDatasetPredicting ? 'Calculating model estimate…' : 'Calculate separate dataset estimate'}
                  </button>
                )}
              </div>
            )}
          </article>
          <article className="panel safety-status-panel">
            <div className="panel-header">
              <h3>Future failure risk</h3>
              <span className={`quality-badge ${futureFailureRisk ? 'good' : ''}`}>
                {futureFailureRisk ? 'Probability forecast' : 'Unavailable'}
              </span>
            </div>
            {futureFailureRisk ? (
              <div className="safety-rul-estimate" role="status" aria-live="polite">
                <span>
                  Failure risk within {futureFailureRisk.horizon} {futureFailureRisk.horizon_unit}
                </span>
                <strong>
                  {(futureFailureRisk.median_probability * 100).toFixed(1)}
                  <span>%</span>
                </strong>
                <small>
                  Median across {futureFailureRisk.prediction_count} assets using their latest non-failure rows · range{' '}
                  {(futureFailureRisk.minimum_probability * 100).toFixed(1)}%–
                  {(futureFailureRisk.maximum_probability * 100).toFixed(1)}% · dataset-tail advisory estimate
                </small>
              </div>
            ) : (
              <>
                <p>{futureFailureRiskError ?? 'No validated future-failure forecast is available for this dataset.'}</p>
                <small>
                  {selectedDataset
                    ? `Selected dataset: ${selectedDataset.name}. Risk forecasts are dataset-specific.`
                    : 'Select a dataset with a trained future-failure forecast.'}
                </small>
              </>
            )}
          </article>
        </section>

        <section className="panel dataset-understanding-panel" id="dataset-understanding" aria-labelledby="dataset-understanding-title">
          <div className="dataset-understanding-heading">
            <div>
              <p className="eyebrow">Automatic dataset understanding</p>
              <h2 id="dataset-understanding-title">Review the detected configuration</h2>
              <p>IronPulse uses header and value-pattern evidence. Suggested meanings are not treated as verified until you confirm them.</p>
            </div>
            {selectedDatasetUnderstanding && (
              <span className={`dataset-config-badge ${selectedDatasetUnderstanding.configuration_status}`}>
                {selectedDatasetUnderstanding.configuration_status.replace(/_/g, ' ')}
              </span>
            )}
          </div>
          {datasetUnderstandingLoading && <p role="status">Profiling selected dataset…</p>}
          {datasetUnderstandingError && <p className="report-error" role="alert">{datasetUnderstandingError}</p>}
          {!datasetUnderstandingLoading && selectedDatasetUnderstanding && (
            <>
              <div className="dataset-profile-summary">
                <div><span>Format</span><strong>{selectedDatasetUnderstanding.source_format?.toUpperCase() || 'Unknown'}</strong></div>
                <div><span>Rows / columns</span><strong>{selectedDatasetUnderstanding.dataset.row_count.toLocaleString()} / {selectedDatasetUnderstanding.dataset.column_count}</strong></div>
                <div><span>Missing values</span><strong>{selectedDatasetUnderstanding.dataset.missing_value_count.toLocaleString()}</strong></div>
                <div><span>Duplicate rows</span><strong>{selectedDatasetUnderstanding.dataset.duplicate_record_count.toLocaleString()}</strong></div>
                <div><span>Machine type</span><strong>{selectedDatasetUnderstanding.detected.machine_type_column ?? 'Not identified'}</strong></div>
                <div><span>Machine identifier</span><strong>{selectedDatasetUnderstanding.detected.machine_identifier ?? 'Not confirmed'}</strong></div>
                <div><span>Time / cycle</span><strong>{selectedDatasetUnderstanding.detected.timestamp ?? 'Not confirmed'}</strong></div>
                <div><span>Detected units</span><strong>{Object.keys(selectedDatasetUnderstanding.detected.units).length
                  ? Object.entries(selectedDatasetUnderstanding.detected.units).map(([column, unit]) => `${column}: ${unit}`).join(', ')
                  : 'Not identified'}</strong></div>
              </div>
              {mappingRecommendation && (
                <div className="mapping-recommendation" aria-live="polite">
                  <div>
                    <strong>Automatic mapping recommendation</strong>
                    <span>{mappingRecommendation.task.replaceAll('_', ' ')}</span>
                  </div>
                  <p>
                    Recommended model: <strong>{mappingRecommendation.recommended_algorithm.replaceAll('_', ' ')}</strong>
                    {' '}· {mappingRecommendation.validation.ready
                      ? 'Mapping is ready.'
                      : 'Review required before training.'}
                  </p>
                  <dl>
                    <div>
                      <dt>Machine ID</dt>
                      <dd>{mappingRecommendation.recommended.asset_column ?? 'Not identified'}</dd>
                    </div>
                    <div>
                      <dt>Time / cycle</dt>
                      <dd>{mappingRecommendation.recommended.time_column ?? 'Not identified'}</dd>
                    </div>
                    <div>
                      <dt>Target</dt>
                      <dd>{mappingRecommendation.recommended.target_column ?? 'Not identified'}</dd>
                    </div>
                    <div>
                      <dt>Target unit</dt>
                      <dd>{mappingRecommendation.recommended.rul_unit ?? 'Confirm manually'}</dd>
                    </div>
                    <div>
                      <dt>Future horizon</dt>
                      <dd>
                        {mappingRecommendation.recommended.horizon === null
                          ? 'Not identified'
                          : `${mappingRecommendation.recommended.horizon} ${mappingRecommendation.recommended.horizon_unit ?? ''}`}
                      </dd>
                    </div>
                    <div>
                      <dt>Features</dt>
                      <dd>{mappingRecommendation.recommended.feature_columns.join(', ') || 'None identified'}</dd>
                    </div>
                  </dl>
                  {mappingRecommendation.validation.warnings.map((warning) => (
                    <small key={warning}>{warning}</small>
                  ))}
                  {mappingRecommendation.validation.missing.map((requirement) => (
                    <small key={requirement}>{requirement}</small>
                  ))}
                  <button
                    type="button"
                    className="secondary-button"
                    onClick={() => applyMappingRecommendation(mappingRecommendation)}
                  >
                    Reapply recommended mapping
                  </button>
                </div>
              )}
              <div className="dataset-capacity-notice">
                <strong>Capacity and operating limits</strong>
                <span>{selectedDatasetUnderstanding.capacity.status}</span>
                {selectedDatasetUnderstanding.capacity.columns.length > 0 && (
                  <small>Specification columns: {selectedDatasetUnderstanding.capacity.columns.join(', ')}</small>
                )}
                <small>Thresholds applied: {selectedDatasetUnderstanding.capacity.thresholds_applied ? 'yes' : 'no'}</small>
              </div>
              <div className="dataset-task-assessments" role="group" aria-label="Dataset task readiness">
                {([
                  ['Failure probability', selectedDatasetUnderstanding.capabilities.failure_prediction],
                  ['Remaining useful life', selectedDatasetUnderstanding.capabilities.rul_prediction],
                  ['Time-series forecasting', selectedDatasetUnderstanding.capabilities.time_series_forecasting],
                ] as const).map(([label, assessment]) => (
                  <article
                    className={`dataset-task-card ${assessment.status === 'Ready' ? 'ready' : 'needs-review'}`}
                    key={label}
                  >
                    <div>
                      <strong>{label}</strong>
                      <span className={assessment.status === 'Ready' ? 'task-ready' : 'task-review'}>
                        {assessment.status}
                      </span>
                    </div>
                    {assessment.missing_requirements.length > 0 && (
                      <small>{assessment.missing_requirements.slice(0, 2).join(' ')}</small>
                    )}
                  </article>
                ))}
              </div>
              <div className="dataset-column-mapping">
                <div className="dataset-column-heading">
                  <h3>Column mappings</h3>
                  <p>Unknown numeric columns may be used as unclassified measurements; assign roles to prevent IDs or labels leaking into training.</p>
                </div>
                <div className="dataset-column-list">
                  {selectedDatasetUnderstanding.columns.map((column) => (
                    <div className="dataset-column-row" key={column.name}>
                      <div>
                        <strong>{column.name}</strong>
                        <small>
                          {column.data_type} · {column.distinct_count.toLocaleString()} distinct · {column.missing_percent}% missing
                          {column.unit ? ` · ${column.unit}` : ''}
                        </small>
                        <small>{column.evidence} · suggestion confidence {Math.round(column.confidence * 100)}%</small>
                      </div>
                      <label>
                        <span className="sr-only">Map {column.name}</span>
                        <select
                          value={datasetColumnRoles[column.name] ?? 'metadata'}
                          onChange={(event) => setDatasetColumnRoles((current) => ({
                            ...current,
                            [column.name]: event.target.value,
                          }))}
                        >
                          {COLUMN_ROLE_OPTIONS.map(([role, label]) => (
                            <option key={role} value={role}>{label}</option>
                          ))}
                        </select>
                      </label>
                    </div>
                  ))}
                </div>
              </div>
              {mappedFailureTarget && (
                <div className="dataset-mapping-controls">
                  <label>
                    Failure class (positive)
                    <select value={positiveClass} onChange={(event) => setPositiveClass(event.target.value)}>
                      <option value="">Select which class means failure</option>
                      {failureClassOptions.map((value) => <option key={value} value={value}>{value}</option>)}
                    </select>
                  </label>
                  <label>
                    Non-failure class
                    <select value={negativeClass} onChange={(event) => setNegativeClass(event.target.value)}>
                      <option value="">Select the non-failure class</option>
                      {failureClassOptions.filter((value) => value !== positiveClass).map((value) => (
                        <option key={value} value={value}>{value}</option>
                      ))}
                    </select>
                  </label>
                </div>
              )}
              {Object.values(datasetColumnRoles).includes('rul_target') && (
                <label className="dataset-rul-unit">
                  RUL target unit
                  <select value={rulUnit} onChange={(event) => setRulUnit(event.target.value)}>
                    <option value="">Confirm unit; do not infer it</option>
                    {['seconds', 'minutes', 'hours', 'days', 'cycles'].map((unit) => (
                      <option key={unit} value={unit}>{unit}</option>
                    ))}
                  </select>
                </label>
              )}
              <div className="dataset-config-actions">
                <button
                  type="button"
                  className="primary-button"
                  disabled={savingDatasetConfiguration}
                  onClick={() => void handleSaveDatasetConfiguration()}
                >
                  {savingDatasetConfiguration ? 'Saving mappings…' : 'Save and validate mappings'}
                </button>
                {datasetConfigurationStatus && <span role="status">{datasetConfigurationStatus}</span>}
              </div>
              {selectedDatasetUnderstanding.missing_information.length > 0 && (
                <details className="dataset-missing-information">
                  <summary>Missing or unverified information ({selectedDatasetUnderstanding.missing_information.length})</summary>
                  <ul>
                    {selectedDatasetUnderstanding.missing_information.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                </details>
              )}
            </>
          )}
        </section>

        <section className={`content-grid overview-grid ${hasLatestModelMetrics ? '' : 'overview-grid-single'}`}>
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
                        RUL target <strong>{selectedDatasetUnderstanding?.capabilities.rul_prediction.target_column ?? selectedDataset.target_column ?? 'RUL'}</strong> is separate from failure label <strong>{selectedDatasetUnderstanding?.capabilities.failure_prediction.target_column ?? 'not confirmed'}</strong>. Use RUL regression for remaining-life estimates and the future-risk forecast above for failure probability.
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

          {hasLatestModelMetrics && (
          <div className="panel">
            <div className="panel-header">
              <h3>Latest model</h3>
              <span className="chart-caption">Validation metrics</span>
            </div>
            <>
              {performanceMetrics.length > 0 && (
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
              )}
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
          </div>
          )}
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
                <p className="panel-subtitle">Train models and review validation results.</p>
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
                  <p>Choose an algorithm and, for AI4I data, a feature set.</p>
                </div>
                <div className={`model-training-controls${supportsAi4iFeatureEngineering ? ' has-feature-set' : ''}`}>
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
                  {supportsAi4iFeatureEngineering && (
                    <label>
                      Feature set
                      <select
                        name="feature_set"
                        value={selectedFeatureSet}
                        onChange={(event) => setSelectedFeatureSet(
                          event.target.value === 'ai4i_engineered_v1' ? 'ai4i_engineered_v1' : 'baseline',
                        )}
                      >
                        <option value="baseline">Raw AI4I features (baseline)</option>
                        <option value="ai4i_engineered_v1">AI4I engineered features (experimental)</option>
                      </select>
                    </label>
                  )}
                  <button type="button" className="primary-button model-train-button" disabled={!canTrain} onClick={handleTrain}>
                    Run training
                  </button>
                </div>
                {supportsAi4iFeatureEngineering && (
                  <p className="model-safety-note">
                    The experimental set adds five derived features. Training and algorithm comparison use the selected set; baseline remains unchanged.
                  </p>
                )}
                {!canTrain && (
                  <p className="model-safety-note">
                    Supervised training is disabled: select a validated binary classification dataset with enough examples.
                  </p>
                )}
                <p className="status-text" role="status" aria-live="polite">{trainingStatus}</p>
              </section>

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

            </div>
          </div>
        </section>

      </main>
    </div>
  )
}

function App() {
  const path = window.location.pathname.replace(/\/+$/, '') || '/'
  if (path === '/live-monitoring') return <LiveMonitoringPage />
  if (path === '/records' || path.startsWith('/records/')) return <RecordsPage />
  return <OperationsDashboard />
}

export default App
