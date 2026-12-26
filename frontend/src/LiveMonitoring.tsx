import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  assessMachineOperatingLimits,
  convertRulEstimateToHours,
  deduplicateByKey,
  filterForecastPointsForChart,
  filterByTimeRange,
  formatBytes,
  formatRuntime,
  formatTimeSeriesValue,
  isReadingStale,
  mergeCompletedForecastSnapshots,
  sortTimePoints,
  splitTimePointsIntoSegments,
  timeRangeCrossesLocalDate,
  type ForecastSnapshot,
  type TimePoint,
} from './liveMonitoringUtils'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
  || (import.meta.env.DEV ? '' : 'https://ironpulse-production-a506cf20.up.railway.app')
)
const LIVE_BACKUPS_DISABLED = !import.meta.env.DEV
const LIVE_SIMULATOR_RESTART_DISABLED = !import.meta.env.DEV
const CHART_FUTURE_PADDING_MS = 20 * 60 * 1000
const MACHINE_IDS = ['MACHINE_001', 'MACHINE_002', 'MACHINE_003']
const MACHINE_LABELS: Record<string, string> = {
  MACHINE_001: 'Electric Motor',
  MACHINE_002: 'Air Compressor',
  MACHINE_003: 'Industrial Water Pump',
}
const SENSOR_LABELS: Partial<Record<keyof SensorValues, string>> = {
  temperature_c: 'Temperature',
  air_temperature_c: 'Air temperature',
  vibration_mm_s: 'Vibration',
  pressure_bar: 'Pressure',
  rotational_speed_rpm: 'Rotational speed',
  torque_nm: 'Torque',
  current_a: 'Electrical current',
  power_kw: 'Power',
  load_fraction: 'Load',
  tool_wear_min: 'Tool wear',
  voltage_v: 'Voltage',
  air_delivery_m3_min: 'Air delivery',
  flow_rate_m3_h: 'Flow rate',
  pump_head_m: 'Pump head',
}
const SCENARIOS = [
  'normal',
  'gradual_deterioration',
  'temperature_rise',
  'vibration_rise',
  'sudden_change',
  'failure',
  'recovery',
]

type SensorValues = {
  temperature_c?: number | null
  air_temperature_c?: number | null
  vibration_mm_s?: number | null
  pressure_bar?: number | null
  rotational_speed_rpm?: number | null
  torque_nm?: number | null
  current_a?: number | null
  power_kw?: number | null
  load_fraction?: number | null
  tool_wear_min?: number | null
  voltage_v?: number | null
  air_delivery_m3_min?: number | null
  flow_rate_m3_h?: number | null
  pump_head_m?: number | null
}

type SimulationEstimate = {
  source: 'simulator'
  remaining_useful_life_cycles: number
}

type Telemetry = {
  machine_id: string
  timestamp: string
  sequence_number: number
  data_source: string
  operating_status: string
  sensor_values: SensorValues
  model_features?: Record<string, string | number>
  units?: Record<string, string>
  simulation_estimate?: SimulationEstimate | null
}

type ReadingReceipt = {
  key: string
  receivedAt: number
}

type FutureFailureForecast = {
  experiment_id: number
  dataset_id: number
  algorithm: string
  model_version: string
  horizon: number
  horizon_unit: string
  status: string
  probability: number | null
  risk_category: string | null
  reason?: string | null
}

type HealthObservation = {
  machine_id: string
  sequence_number: number
  observation_timestamp: string
  data_source: string
  status: string
  health_index: number | null
  raw_health_index: number | null
  previous_health_index: number | null
  elapsed_seconds: number | null
  degradation_rate: number | null
  degradation_rate_change: number | null
  degradation_acceleration: number | null
  degradation_trend: string
  baseline_status: string
  baseline_readings: number
  method: string
  model_version: string
  reliability: string
  data_quality: {
    status: string
    reason?: string | null
    available_sensor_count?: number
    sensor_count?: number
    baseline_readings?: number
    rolling_readings?: number
  }
  feature_scores: Record<string, {
    current_value: number
    baseline_median: number
    baseline_scale: number
    z_score: number
    squared_distance: number
  }>
  event_flags: {
    abnormal_behavior?: boolean
    scenario?: string | null
    simulated_failure_event?: boolean
    raw_health_drop?: boolean
    temporary_fluctuation?: boolean
    sudden_deterioration?: boolean
  }
  reason?: string | null
}

type Machine = {
  machine_id: string
  name?: string
  equipment_type?: string
  location?: string
  machine_type: string
  state: string
  scenario: string
  last_error: string | null
  current_run_started_at: string | null
  cumulative_runtime_seconds: number
  latest_reading: Telemetry | null
}

type Prediction = {
  machine_id: string
  prediction_timestamp: string
  data_source?: string
  prediction_status: string
  failure_prediction: {
    probability: number | null
    risk_category: string | null
    reason?: string
  }
  forecasting: {
    forecast: number | null
    status: string
    reason?: string
    method?: string
    forecast_steps?: number
    sample_interval_seconds?: number
    sensor_forecasts?: Record<string, SensorForecast>
  }
  rul: {
    estimate: number | null
    unit?: string | null
    status: string
    method?: string
    reason?: string
    experiment_id?: number | null
    dataset_id?: number | null
  }
  future_failure_forecasts?: FutureFailureForecast[]
  health?: HealthObservation
}

type MachineAlert = {
  id: number
  machine_id: string
  category: string
  severity: string
  reason: string
  details: Record<string, unknown>
  status: 'open' | 'acknowledged' | 'resolved'
  created_at: string
  acknowledged_at: string | null
  resolved_at: string | null
}

type AlertConfiguration = {
  failure_probability_threshold: number
  low_rul_threshold: number | null
  temperature_max_c: number | null
  vibration_max_mm_s: number | null
  diagnostic_pre_event_seconds: number
  diagnostic_post_event_seconds: number
  diagnostic_retention_days: number
}

type LiveEvent = {
  type: 'telemetry' | 'prediction' | 'alert'
  data: Telemetry | Prediction | MachineAlert
}

type SensorSummary = {
  machine_id: string
  interval_start: string
  interval_end: string
  valid_measurements: number
  sensors: Record<string, {
    minimum: number
    maximum: number
    average: number
    standard_deviation: number
    trend_per_second: number | null
  }>
}

type RollingSensorMetric = {
  minimum: number
  maximum: number
  average: number
  standard_deviation: number | null
  trend_per_second: number | null
  trend: string
}

type RollingSensorSummary = {
  machine_id: string
  sample_count: number
  window_sample_count: number
  rolling_window_readings: number
  sensors: Record<string, RollingSensorMetric>
}

type SensorForecast = {
  status: string
  unit?: string | null
  reason?: string | null
  validation?: {
    points: number
    mae: number
    persistence_mae: number
  }
  forecast: Array<{ timestamp: string; value: number }>
}

type StorageStatus = {
  database_size_bytes: number
  raw_buffer_size_bytes: number
  raw_buffer_readings: number
  aggregated_sensor_size_bytes: number
  prediction_history_size_bytes: number
  prediction_history_records: number
  health_history_size_bytes: number
  health_history_records: number
  diagnostic_data_size_bytes: number
  uploaded_files_size_bytes: number
  artifacts_size_bytes: number
  reports_size_bytes: number
  backups_size_bytes: number
  drift_feed_size_bytes: number
  additional_file_storage_size_bytes: number
  disk_total_bytes: number
  disk_used_bytes: number
  available_disk_bytes: number
  disk_space_warning: boolean
  low_disk_warning_threshold_bytes: number
}

type Capability = {
  available: boolean
  status: string
  reason: string | null
}

type PredictionCapabilities = {
  failure_prediction: Capability
  future_failure_forecast?: Capability & {
    supported_horizons: Array<{
      horizon: number
      unit: string
      experiment_id: number
      dataset_id: number
      algorithm: string
    }>
  }
  forecasting: Capability
  rul: Capability & {
    experiment_id?: number | null
    dataset_id?: number | null
    unit?: string | null
  }
}

type SchedulerStatus = {
  running: boolean
  interval_seconds: number
  machines: Record<string, { status: string; scheduler_state?: string }>
}

type SimulatorStatus = {
  interval_seconds: number
  machines: Machine[]
}

function getCapabilityDescription(capability?: Capability): string {
  if (!capability || capability.status === 'checking') {
    return 'Checking model compatibility.'
  }
  if (capability.reason) return capability.reason
  return capability.available
    ? 'A compatible model is available.'
    : 'No compatible model is available.'
}

function apiUrl(path: string) {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`
}

function websocketUrl(path: string) {
  const baseUrl = API_BASE_URL || window.location.origin
  const url = new URL(path, baseUrl)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  return url.toString()
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init)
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
  if (!response.ok || body.detail) {
    throw new Error(body.detail ?? `Request failed: ${response.status}`)
  }
  return body as T
}

function isLiveEvent(value: unknown): value is LiveEvent {
  if (typeof value !== 'object' || value === null || !('type' in value) || !('data' in value)) {
    return false
  }
  const event = value as { type: unknown; data: unknown }
  return (event.type === 'telemetry' || event.type === 'prediction' || event.type === 'alert')
    && typeof event.data === 'object'
    && event.data !== null
    && 'machine_id' in event.data
}

function TimeSeriesChart({
  title,
  unit,
  points,
  forecastPoints,
  gapThresholdMs = Number.POSITIVE_INFINITY,
  emptyMessage,
  description,
  badge,
  timeWindow,
}: {
  title: string
  unit: string
  points: TimePoint[]
  forecastPoints?: TimePoint[]
  gapThresholdMs?: number
  emptyMessage: string
  description?: string
  badge?: string
  timeWindow: { start: number; end: number }
}) {
  const isProbability = unit === 'probability'
  const isHealth = unit === 'health'
  const isPercentage = isProbability || isHealth
  const isRul = title.toLowerCase().includes('remaining')
  const isSimulatorEstimate = title.toLowerCase().includes('simulator-only')
  const forecastExpected = forecastPoints !== undefined
  const forecastInput = forecastPoints ?? []
  const tone = isProbability
    ? 'probability'
    : isSimulatorEstimate
      ? 'simulator'
      : isRul
        ? 'rul'
        : 'sensor'
  const withinRange = (timestamp: string) => {
    const milliseconds = Date.parse(timestamp)
    return Number.isFinite(milliseconds)
      && milliseconds >= timeWindow.start
      && milliseconds <= timeWindow.end
  }
  const actualSegments = splitTimePointsIntoSegments(points, gapThresholdMs)
    .map((segment) => segment.filter((point) => withinRange(point.timestamp)))
    .filter((segment) => segment.length > 0)
  const forecastSegments = splitTimePointsIntoSegments(forecastInput, gapThresholdMs)
    .map((segment) => filterForecastPointsForChart(
      segment,
      timeWindow.end,
      CHART_FUTURE_PADDING_MS,
    ))
    .filter((segment) => segment.length > 0)
  const numericActualSegments = actualSegments
    .map((segment) => segment.filter(
      (point): point is { timestamp: string; value: number } =>
        typeof point.value === 'number' && Number.isFinite(point.value),
    ))
    .filter((segment) => segment.length > 0)
  const numericForecastSegments = forecastSegments
    .map((segment) => segment.filter(
      (point): point is { timestamp: string; value: number } =>
        typeof point.value === 'number' && Number.isFinite(point.value),
    ))
    .filter((segment) => segment.length > 0)
  const actualValues = numericActualSegments.flat()
  const futureValues = numericForecastSegments.flat()
  const timeDomain = {
    start: timeWindow.start,
    end: timeWindow.end + CHART_FUTURE_PADDING_MS,
  }

  const formatValue = (value: number) => formatTimeSeriesValue(value, unit)

  if (actualValues.length === 0 && futureValues.length === 0) {
    return (
      <article
        className="live-chart-card"
        data-chart-tone={tone}
      >
        <header className="live-chart-header">
          <div>
            <div className="live-chart-title-row">
              <h4>{title}</h4>
              {badge && <span className="live-chart-method-badge">{badge}</span>}
            </div>
            {description && <p className="live-chart-description">{description}</p>}
          </div>
          <span className="live-chart-observation-count">0 <span>points</span></span>
        </header>
        <p className="live-chart-empty">{emptyMessage}</p>
      </article>
    )
  }

  const width = 860
  const height = 440
  const margin = { top: 24, right: 36, bottom: 54, left: 84 }
  const plotWidth = width - margin.left - margin.right
  const plotHeight = height - margin.top - margin.bottom
  const measuredStats = actualValues.map((point) => point.value)
  const plottedValues = [
    ...measuredStats,
    ...futureValues.map((point) => point.value),
  ].map((value) => (isProbability ? value * 100 : value))
  const minValue = Math.min(...plottedValues)
  const maxValue = Math.max(...plottedValues)
  const span = maxValue - minValue || Math.max(Math.abs(maxValue) * 0.05, 1)
  const paddedMinimum = minValue - span * 0.05
  const scaleMin = isPercentage
    ? 0
    : isRul && minValue >= 0
      ? Math.max(0, paddedMinimum)
      : paddedMinimum
  const scaleMax = isPercentage ? 100 : maxValue + span * 0.05
  const scaleRange = scaleMax - scaleMin
  const firstTime = timeDomain.start
  const lastTime = timeDomain.end
  const timeSpan = lastTime - firstTime || 1
  const includeCalendarDate = timeSpan >= 24 * 60 * 60 * 1000
    || timeRangeCrossesLocalDate(firstTime, lastTime)
  const xFor = (timestamp: string) => (
    margin.left + ((Date.parse(timestamp) - firstTime) / timeSpan) * plotWidth
  )
  const yFor = (value: number) => (
    margin.top + ((scaleMax - value) / scaleRange) * plotHeight
  )
  const makeLinePath = (segments: Array<Array<{ timestamp: string; value: number }>>) => (
    segments.map((segment) => segment.map((point, index) => (
      `${index === 0 ? 'M' : 'L'} ${xFor(point.timestamp).toFixed(1)} ${yFor(
        isProbability ? point.value * 100 : point.value,
      ).toFixed(1)}`
    )).join(' ')).join(' ')
  )
  const linePath = makeLinePath(numericActualSegments)
  const latestActualPoint = sortTimePoints(
    points.filter((point) => withinRange(point.timestamp)),
  ).at(-1) ?? null
  const latestObserved = (
    latestActualPoint
    && typeof latestActualPoint.value === 'number'
    && Number.isFinite(latestActualPoint.value)
  ) ? {
    timestamp: latestActualPoint.timestamp,
    value: latestActualPoint.value,
  } : null
  const latestForecast = futureValues.at(-1) ?? null
  const forecastLineSegments = numericForecastSegments
  const forecastLinePath = makeLinePath(forecastLineSegments)
  const low = measuredStats.length > 0 ? Math.min(...measuredStats) : null
  const high = measuredStats.length > 0 ? Math.max(...measuredStats) : null
  const change = actualValues.length > 0 && latestObserved
    ? latestObserved.value - actualValues[0].value
    : null
  const markerStep = Math.max(1, Math.ceil(actualValues.length / 40))
  const markerPoints = actualValues.flatMap((point, index) => (
    index % markerStep === 0 || index === actualValues.length - 1
      ? [{ point, index }]
      : []
  ))
  const forecastMarkerStep = Math.max(1, Math.ceil(futureValues.length / 40))
  const forecastMarkerPoints = futureValues.flatMap((point, index) => (
    index % forecastMarkerStep === 0 || index === futureValues.length - 1
      ? [{ point, index }]
      : []
  ))
  const dateFormat = new Intl.DateTimeFormat(undefined, {
    ...(includeCalendarDate ? { month: 'short', day: 'numeric' } : {}),
    hour: 'numeric',
    minute: '2-digit',
  })
  const preciseDateFormat = new Intl.DateTimeFormat(undefined, {
    ...(includeCalendarDate ? { month: 'short', day: 'numeric' } : {}),
    hour: 'numeric',
    minute: '2-digit',
    second: '2-digit',
  })
  const tickFractions = [0, 0.25, 0.5, 0.75, 1]
  const hasForecast = futureValues.length > 0
  const forecastAwaitingRefresh = forecastExpected && forecastInput.length > 0 && !hasForecast
  const xNow = xFor(new Date(timeWindow.end).toISOString())
  const actualSeriesLabel = isProbability || isHealth || isRul ? 'estimates' : 'observed'
  const actualPointLabel = actualSeriesLabel === 'observed' ? 'Observed' : 'Estimate'
  const currentLabel = forecastExpected
    ? 'Current reading'
    : isRul || isProbability
      ? 'Latest estimate'
      : 'Current reading'
  return (
    <article
      className="live-chart-card"
      data-chart-tone={tone}
      data-has-forecast={forecastExpected}
    >
      <header className="live-chart-header">
        <div>
          <div className="live-chart-title-row">
            <h4>{title}</h4>
            {badge && <span className="live-chart-method-badge">{badge}</span>}
          </div>
          {description && <p className="live-chart-description">{description}</p>}
        </div>
        <span className="live-chart-observation-count">
          {actualValues.length.toLocaleString()} <span>{actualSeriesLabel}</span>
          {forecastExpected && (
            <>
              {' · '}
              {hasForecast
                ? <>{futureValues.length.toLocaleString()} <span>forecast</span></>
                : <span>{forecastAwaitingRefresh ? 'awaiting refresh' : 'forecast unavailable'}</span>}
            </>
          )}
        </span>
      </header>
      {forecastExpected && (
        <div className="live-chart-legend" aria-label="Chart series legend">
          <span><i className="live-chart-legend-observed" />Observed</span>
          <span><i className="live-chart-legend-forecast" />Forecast</span>
          <span><i className="live-chart-legend-now" />Now</span>
        </div>
      )}
      <div className="live-chart-stat-grid" aria-label={`${title} summary`}>
        <div className="live-chart-stat live-chart-stat-latest">
          <span>{currentLabel}</span>
          <strong>{latestObserved ? formatValue(latestObserved.value) : 'Unavailable'}</strong>
          {latestObserved && (
            <small>{preciseDateFormat.format(new Date(Date.parse(latestObserved.timestamp)))}</small>
          )}
        </div>
        {forecastExpected && (
          <div className="live-chart-stat live-chart-stat-forecast">
            <span>Forecast end</span>
            <strong>
              {latestForecast
                ? formatValue(latestForecast.value)
                : forecastAwaitingRefresh
                  ? 'Awaiting refresh'
                  : 'Unavailable'}
            </strong>
            {latestForecast && (
              <small>{preciseDateFormat.format(new Date(Date.parse(latestForecast.timestamp)))}</small>
            )}
          </div>
        )}
        <div className="live-chart-stat">
          <span>{forecastExpected ? 'Observed low' : 'Low'}</span>
          <strong>{low === null ? 'Unavailable' : formatValue(low)}</strong>
        </div>
        <div className="live-chart-stat">
          <span>{forecastExpected ? 'Observed high' : 'High'}</span>
          <strong>{high === null ? 'Unavailable' : formatValue(high)}</strong>
        </div>
        <div className="live-chart-stat">
          <span>{forecastExpected ? 'Observed change' : 'Change'}</span>
          <strong>{change === null ? 'Unavailable' : `${change > 0 ? '+' : ''}${formatValue(change)}`}</strong>
        </div>
      </div>
      <div className="live-chart-plot">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title} over time`}>
          {tickFractions.map((fraction) => {
            const y = margin.top + fraction * plotHeight
            const value = scaleMax - fraction * scaleRange
            return (
              <g key={fraction}>
                <line className="live-chart-grid-line" x1={margin.left} x2={width - margin.right} y1={y} y2={y} />
                <text className="live-chart-label" x={margin.left - 7} y={y + 3} textAnchor="end">
                  {isPercentage ? `${Math.round(value)}%` : value.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                </text>
              </g>
            )
          })}
          {tickFractions.map((fraction) => {
            const x = margin.left + fraction * plotWidth
            const timestamp = firstTime + fraction * timeSpan
            return (
              <g key={fraction}>
                <line className="live-chart-time-grid-line" x1={x} x2={x} y1={margin.top} y2={height - margin.bottom} />
                <text
                  className="live-chart-label"
                  x={x}
                  y={height - 12}
                  textAnchor={fraction === 0 ? 'start' : fraction === 1 ? 'end' : 'middle'}
                >
                  {dateFormat.format(new Date(timestamp))}
                </text>
              </g>
            )
          })}
          <path className="live-chart-line" d={linePath} />
          {forecastExpected && (
            <>
              <line
                className="live-chart-now-line"
                x1={xNow}
                x2={xNow}
                y1={margin.top}
                y2={height - margin.bottom}
              />
              <text className="live-chart-now-label" x={xNow + 5} y={margin.top + 12}>NOW</text>
              <path className="live-chart-forecast-line" d={forecastLinePath} />
            </>
          )}
          {markerPoints.map(({ point, index }) => {
            const isLatest = index === actualValues.length - 1
            const x = xFor(point.timestamp)
            const y = yFor(isProbability ? point.value * 100 : point.value)
            return (
              <circle
                key={`${point.timestamp}-${point.value}-${index}`}
                className={`live-chart-point${isLatest ? ' live-chart-point-latest' : ''}`}
                cx={x}
                cy={y}
                r={isLatest ? 5 : 3}
              >
                <title>
                  {actualPointLabel} · {new Date(point.timestamp).toLocaleString()}: {formatValue(point.value)}
                </title>
              </circle>
            )
          })}
          {forecastMarkerPoints.map(({ point, index }) => (
            <circle
              key={`forecast-${point.timestamp}-${point.value}-${index}`}
              className="live-chart-point live-chart-forecast-point"
              cx={xFor(point.timestamp)}
              cy={yFor(isProbability ? point.value * 100 : point.value)}
              r={index === futureValues.length - 1 ? 4.5 : 3}
            >
              <title>
                Forecast · {new Date(point.timestamp).toLocaleString()}: {formatValue(point.value)}
              </title>
            </circle>
          ))}
        </svg>
      </div>
      <footer className="live-chart-footer">
        <span>
          {forecastExpected
            ? `Observed and forecast ${unit} over time`
            : isProbability
              ? 'Failure probability'
              : isHealth
                ? 'Health Index'
                : unit} over time
        </span>
        <span>{dateFormat.format(new Date(firstTime))} – {dateFormat.format(new Date(lastTime))}</span>
      </footer>
    </article>
  )
}

export default function LiveMonitoring() {
  const [machines, setMachines] = useState<Machine[]>([])
  const [selectedMachineId, setSelectedMachineId] = useState(MACHINE_IDS[0])
  const [liveReadings, setLiveReadings] = useState<Record<string, Telemetry>>({})
  const [readingReceipts, setReadingReceipts] = useState<Record<string, ReadingReceipt>>({})
  const [telemetryHistory, setTelemetryHistory] = useState<Record<string, Telemetry[]>>({})
  const [livePredictions, setLivePredictions] = useState<Record<string, Prediction>>({})
  const [sensorForecastsByMachine, setSensorForecastsByMachine] = useState<
    Record<string, Record<string, ForecastSnapshot<SensorForecast>>>
  >({})
  const [alerts, setAlerts] = useState<MachineAlert[]>([])
  const [alertConfig, setAlertConfig] = useState<AlertConfiguration | null>(null)
  const [alertThresholds, setAlertThresholds] = useState({
    failureProbability: '0.75',
    temperatureMax: '',
    vibrationMax: '',
  })
  const [sensorSummaries, setSensorSummaries] = useState<SensorSummary[]>([])
  const [rollingSummary, setRollingSummary] = useState<RollingSensorSummary | null>(null)
  const [predictionHistory, setPredictionHistory] = useState<Prediction[]>([])
  const [healthHistory, setHealthHistory] = useState<HealthObservation[]>([])
  const [capabilities, setCapabilities] = useState<PredictionCapabilities | null>(null)
  const [scheduler, setScheduler] = useState<SchedulerStatus | null>(null)
  const [storage, setStorage] = useState<StorageStatus | null>(null)
  const [socketStatus, setSocketStatus] = useState('connecting')
  const [selectedRangeMinutes, setSelectedRangeMinutes] = useState(60)
  const [predictionIntervalInput, setPredictionIntervalInput] = useState('5')
  const [sensorIntervalInput, setSensorIntervalInput] = useState('5')
  const [simulatorIntervalSeconds, setSimulatorIntervalSeconds] = useState<number | null>(null)
  const [scenarioInputs, setScenarioInputs] = useState<Record<string, string>>({})
  const [actionBusy, setActionBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())

  const noteReadingReceived = useCallback((reading: Telemetry) => {
    const key = `${reading.sequence_number}:${reading.timestamp}`
    setReadingReceipts((previous) => {
      if (previous[reading.machine_id]?.key === key) return previous
      return {
        ...previous,
        [reading.machine_id]: { key, receivedAt: Date.now() },
      }
    })
  }, [])

  const refreshStatus = useCallback(async () => {
    const [simulatorStatus, capabilityStatus, schedulerStatus, storageStatus, alertList] = await Promise.all([
      fetchJson<SimulatorStatus>('/api/simulator/status'),
      fetchJson<PredictionCapabilities>('/api/streaming/prediction-capabilities'),
      fetchJson<SchedulerStatus>('/api/streaming/prediction-scheduler'),
      fetchJson<StorageStatus>('/api/storage/status'),
      fetchJson<MachineAlert[]>('/api/alerts?limit=100'),
    ])
    setMachines(simulatorStatus.machines)
    for (const machine of simulatorStatus.machines) {
      if (machine.latest_reading) noteReadingReceived(machine.latest_reading)
    }
    setSensorIntervalInput(String(simulatorStatus.interval_seconds))
    setSimulatorIntervalSeconds(simulatorStatus.interval_seconds)
    setCapabilities(capabilityStatus)
    setScheduler(schedulerStatus)
    setPredictionIntervalInput(String(schedulerStatus.interval_seconds))
    setStorage(storageStatus)
    setAlerts(alertList)
  }, [noteReadingReceived])

  useEffect(() => {
    let active = true
    const refresh = async () => {
      try {
        await refreshStatus()
        if (active) setError(null)
      } catch (requestError) {
        if (active) setError(requestError instanceof Error ? requestError.message : 'Could not load live monitoring status.')
      }
    }
    void refresh()
    const poll = window.setInterval(() => void refresh(), 10000)
    const clock = window.setInterval(() => setNow(Date.now()), 1000)
    return () => {
      active = false
      window.clearInterval(poll)
      window.clearInterval(clock)
    }
  }, [refreshStatus])

  useEffect(() => {
    let active = true
    const sendActivity = () => {
      void fetchJson('/api/simulator/activity', { method: 'POST' }).catch((requestError) => {
        if (active) {
          setError(requestError instanceof Error
            ? requestError.message
            : 'Could not refresh simulator activity.')
        }
      })
    }
    sendActivity()
    const heartbeat = window.setInterval(sendActivity, 30_000)
    return () => {
      active = false
      window.clearInterval(heartbeat)
    }
  }, [])

  useEffect(() => {
    const stopSimulatorOnPageHide = () => {
      if (!navigator.sendBeacon(apiUrl('/api/simulator/stop'))) {
        console.warn('Simulator stop beacon failed; backend idle timeout will stop it.')
      }
    }
    window.addEventListener('pagehide', stopSimulatorOnPageHide)
    return () => window.removeEventListener('pagehide', stopSimulatorOnPageHide)
  }, [])

  useEffect(() => {
    let active = true
    fetchJson<AlertConfiguration>('/api/alerts/config')
      .then((configuration) => {
        if (!active) return
        setAlertConfig(configuration)
        setAlertThresholds({
          failureProbability: String(configuration.failure_probability_threshold),
          temperatureMax: configuration.temperature_max_c === null
            ? ''
            : String(configuration.temperature_max_c),
          vibrationMax: configuration.vibration_max_mm_s === null
            ? ''
            : String(configuration.vibration_max_mm_s),
        })
      })
      .catch((requestError) => {
        if (active) setError(requestError instanceof Error ? requestError.message : 'Could not load alert settings.')
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    let disposed = false
    let socket: WebSocket | null = null
    let reconnectTimer: number | undefined
    let reconnectDelay = 1000

    const connect = () => {
      if (disposed) return
      socket = new WebSocket(websocketUrl('/api/streaming/ws'))
      socket.onopen = () => {
        reconnectDelay = 1000
        setSocketStatus('connected')
      }
      socket.onmessage = (message) => {
        try {
          const parsed: unknown = JSON.parse(String(message.data))
          if (!isLiveEvent(parsed)) throw new Error('Received an invalid live update.')
          if (parsed.type === 'telemetry') {
            const reading = parsed.data as Telemetry
            noteReadingReceived(reading)
            setLiveReadings((previous) => ({ ...previous, [reading.machine_id]: reading }))
            setTelemetryHistory((previous) => {
              const readings = new Map<string, Telemetry>(
                (previous[reading.machine_id] ?? []).map((item) => [
                  `${item.machine_id}:${item.sequence_number}`,
                  item,
                ] as const),
              )
              readings.set(`${reading.machine_id}:${reading.sequence_number}`, reading)
              return {
                ...previous,
                [reading.machine_id]: [...readings.values()]
                  .sort((left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp))
                  .slice(-1000),
              }
            })
            setMachines((previous) => previous.map((machine) => (
              machine.machine_id === reading.machine_id
                ? { ...machine, latest_reading: reading }
                : machine
            )))
          } else if (parsed.type === 'prediction') {
            const prediction = parsed.data as Prediction
            setLivePredictions((previous) => ({ ...previous, [prediction.machine_id]: prediction }))
            setSensorForecastsByMachine((previous) => {
              const current = previous[prediction.machine_id] ?? {}
              const merged = mergeCompletedForecastSnapshots(current, [{
                predictionTimestamp: prediction.prediction_timestamp,
                method: prediction.forecasting.method,
                forecasts: prediction.forecasting.sensor_forecasts,
              }])
              return merged === current
                ? previous
                : { ...previous, [prediction.machine_id]: merged }
            })
          } else {
            const alert = parsed.data as MachineAlert
            setAlerts((previous) => [
              alert,
              ...previous.filter((item) => item.id !== alert.id),
            ].sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at)).slice(0, 100))
          }
        } catch (parseError) {
          setError(parseError instanceof Error ? parseError.message : 'Could not read live update.')
        }
      }
      socket.onclose = () => {
        if (disposed) return
        setSocketStatus('reconnecting')
        reconnectTimer = window.setTimeout(connect, reconnectDelay)
        reconnectDelay = Math.min(reconnectDelay * 2, 10000)
      }
      socket.onerror = () => socket?.close()
    }

    connect()
    return () => {
      disposed = true
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer)
      socket?.close()
    }
  }, [noteReadingReceived])

  useEffect(() => {
    let active = true
    let inFlight = false
    const refreshMachineHistory = async () => {
      if (inFlight) return
      inFlight = true
      const query = `machine_id=${encodeURIComponent(selectedMachineId)}&limit=1440`
      try {
        const [summaries, history, sensorHistory, health] = await Promise.all([
          fetchJson<SensorSummary[]>(`/api/streaming/sensor-summaries?${query}`),
          fetchJson<Prediction[]>(`/api/streaming/prediction-history?machine_id=${encodeURIComponent(selectedMachineId)}&limit=1000`),
          fetchJson<{
            readings: Telemetry[]
            summary: RollingSensorSummary
          }>(`/api/sensors/history/${encodeURIComponent(selectedMachineId)}`),
          fetchJson<HealthObservation[]>(`/api/streaming/health-history?machine_id=${encodeURIComponent(selectedMachineId)}&limit=1000`),
        ])
        if (!active) return
        setSensorSummaries(summaries)
        setPredictionHistory(history)
        setHealthHistory(health)
        setRollingSummary(sensorHistory.summary)
        setSensorForecastsByMachine((previous) => {
          const current = previous[selectedMachineId] ?? {}
          const merged = mergeCompletedForecastSnapshots(
            current,
            history.map((prediction) => ({
              predictionTimestamp: prediction.prediction_timestamp,
              method: prediction.forecasting.method,
              forecasts: prediction.forecasting.sensor_forecasts,
            })),
          )
          return merged === current
            ? previous
            : { ...previous, [selectedMachineId]: merged }
        })
        setTelemetryHistory((previous) => {
          const readings = new Map<string, Telemetry>(
            (previous[selectedMachineId] ?? []).map((item) => [
              `${item.machine_id}:${item.sequence_number}`,
              item,
            ] as const),
          )
          for (const reading of sensorHistory.readings) {
            readings.set(`${reading.machine_id}:${reading.sequence_number}`, reading)
          }
          return {
            ...previous,
            [selectedMachineId]: [...readings.values()]
              .sort((left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp))
              .slice(-1000),
          }
        })
        const latestHistoricalPrediction = history.at(-1)
        if (latestHistoricalPrediction) {
          setLivePredictions((previous) => ({
            ...previous,
            [selectedMachineId]: latestHistoricalPrediction,
          }))
        }
        const latest = sensorHistory.readings.at(-1)
        if (latest) {
          noteReadingReceived(latest)
          setLiveReadings((previous) => ({ ...previous, [selectedMachineId]: latest }))
        }
      } catch (requestError) {
        if (active) setError(requestError instanceof Error ? requestError.message : 'Could not load machine history.')
      } finally {
        inFlight = false
      }
    }
    void refreshMachineHistory()
    const pollingFallback = window.setInterval(() => void refreshMachineHistory(), 5000)
    return () => {
      active = false
      window.clearInterval(pollingFallback)
    }
  }, [noteReadingReceived, selectedMachineId])

  const selectedMachine = machines.find((machine) => machine.machine_id === selectedMachineId)
  const scenarioInput = scenarioInputs[selectedMachineId] ?? selectedMachine?.scenario ?? 'normal'
  const latestReading = liveReadings[selectedMachineId] ?? selectedMachine?.latest_reading ?? null
  const latestReadingTimestamp = latestReading ? Date.parse(latestReading.timestamp) : Number.NaN
  const chartNow = Number.isFinite(latestReadingTimestamp) ? latestReadingTimestamp : now
  const sourceLabel = latestReading?.data_source === 'simulated'
    ? 'Simulated source'
    : latestReading
      ? `Sensor source · ${latestReading.data_source.toUpperCase()}`
      : 'Source unavailable'
  const operatingLimits = assessMachineOperatingLimits(
    selectedMachine?.equipment_type,
    latestReading?.sensor_values,
  )
  const latestPrediction = livePredictions[selectedMachineId] ?? null
  const latestHistoricalHealth = healthHistory.at(-1)
  const latestHealth = latestPrediction?.health
    ?? (latestHistoricalHealth?.machine_id === selectedMachineId
      ? latestHistoricalHealth
      : null)
  const selectedRollingSummary = rollingSummary?.machine_id === selectedMachineId
    ? rollingSummary
    : null
  const futureForecastModels = capabilities?.future_failure_forecast?.supported_horizons ?? []
  const primaryForecastModel = futureForecastModels[0]
  const primaryForecastHorizon = primaryForecastModel
    ? `${primaryForecastModel.horizon} ${primaryForecastModel.unit}`
    : null
  const completedSensorForecasts = Object.entries(
    sensorForecastsByMachine[selectedMachineId] ?? {},
  )
  const completedSensorForecastByField = new Map(completedSensorForecasts)
  const primarySensorFields = new Set([
    'temperature_c',
    'vibration_mm_s',
    'pressure_bar',
    'rotational_speed_rpm',
    'torque_nm',
    'current_a',
  ])
  const additionalSensorForecasts = completedSensorForecasts.filter(
    ([sensorName]) => !primarySensorFields.has(sensorName),
  )
  const cutoff = chartNow - selectedRangeMinutes * 60 * 1000
  const chartTimeWindow = { start: cutoff, end: chartNow }
  const sensorGapThresholdMs = 2 * 60 * 1000
  const predictionGapThresholdMs = Math.max(
    15_000,
    (scheduler?.interval_seconds ?? 5) * 3_000,
  )
  const simulatorGapThresholdMs = Math.max(
    15_000,
    (Number(sensorIntervalInput) || 5) * 3_000,
  )
  const visibleSummaries = useMemo(
    () => filterByTimeRange(
      sensorSummaries,
      (summary) => summary.interval_end,
      cutoff,
      chartNow,
    ),
    [sensorSummaries, cutoff, chartNow],
  )
  const visiblePredictions = useMemo(
    () => filterByTimeRange(
      predictionHistory,
      (item) => item.prediction_timestamp,
      cutoff,
      chartNow,
    ),
    [predictionHistory, cutoff, chartNow],
  )
  const visibleTelemetry = useMemo(
    () => filterByTimeRange(
      telemetryHistory[selectedMachineId] ?? [],
      (item) => item.timestamp,
      cutoff,
      chartNow,
    ),
    [telemetryHistory, selectedMachineId, cutoff, chartNow],
  )

  const getSensorPoints = (field: keyof SensorValues): TimePoint[] => {
    const pointsByTimestamp = new Map<number, TimePoint>()
    visibleSummaries.forEach((summary) => {
      const point = {
        timestamp: summary.interval_end,
        value: summary.sensors[field]?.average ?? null,
      }
      pointsByTimestamp.set(Date.parse(point.timestamp), point)
    })
    if (
      latestReading
      && Date.parse(latestReading.timestamp) >= cutoff
      && Date.parse(latestReading.timestamp) <= chartNow
    ) {
      const timestamp = latestReading.timestamp
      const timestampKey = Date.parse(timestamp)
      const value = latestReading.sensor_values[field]
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        if (!pointsByTimestamp.has(timestampKey)) {
          pointsByTimestamp.set(timestampKey, { timestamp, value: null })
        }
      } else {
        pointsByTimestamp.set(timestampKey, { timestamp, value })
      }
    }
    return sortTimePoints([...pointsByTimestamp.values()])
  }

  const getPredictionPoints = (selector: (item: Prediction) => number | null): TimePoint[] => {
    const predictions = deduplicateByKey(
      latestPrediction
        && Date.parse(latestPrediction.prediction_timestamp) >= cutoff
        && Date.parse(latestPrediction.prediction_timestamp) <= chartNow
        ? [...visiblePredictions, latestPrediction]
        : visiblePredictions,
      (prediction) => `${prediction.machine_id}:${prediction.prediction_timestamp}`,
    )
    const points = predictions.map((item) => ({
      timestamp: item.prediction_timestamp,
      value: selector(item),
    }))
    return sortTimePoints(points)
  }

  const getRulPoints = (): TimePoint[] => {
    const activeExperimentId = capabilities?.rul.experiment_id
    return getPredictionPoints((item) => {
      if (
        activeExperimentId != null
        && item.rul.experiment_id !== activeExperimentId
      ) {
        return null
      }
      const sampleIntervalSeconds = item.forecasting.sample_interval_seconds
        ?? (item.data_source === 'simulated' ? simulatorIntervalSeconds : null)
      return convertRulEstimateToHours(
        item.rul.estimate,
        item.rul.unit,
        sampleIntervalSeconds,
      )
    })
  }

  const getFutureForecastPoints = (experimentId: number): TimePoint[] => (
    getPredictionPoints((item) => item.future_failure_forecasts
      ?.find((forecast) => forecast.experiment_id === experimentId && forecast.status === 'completed')
      ?.probability ?? null)
  )

  const getSensorForecastPoints = (
    forecast: SensorForecast,
  ): TimePoint[] => sortTimePoints(forecast.forecast.map((point) => ({
    timestamp: point.timestamp,
    value: point.value,
  })))

  const getSensorForecastChartDetails = (field: keyof SensorValues) => {
    const snapshot = completedSensorForecastByField.get(field)
    if (!snapshot) return undefined
    const { forecast } = snapshot
    const sensorName = String(field)
    const unit = forecast.unit ?? latestReading?.units?.[sensorName] ?? ''
    const forecastTime = new Date(snapshot.predictionTimestamp).toLocaleTimeString()
    const validationDescription = forecast.validation
      ? `Chronological holdout MAE ${forecast.validation.mae.toFixed(3)}${unit ? ` ${unit}` : ''} `
        + `vs persistence ${forecast.validation.persistence_mae.toFixed(3)}${unit ? ` ${unit}` : ''}.`
      : 'This sensor trend passed chronological validation against persistence.'

    return {
      forecastPoints: getSensorForecastPoints(forecast),
      description: `${snapshot.method ?? 'Linear trend'} · Last successful forecast ${forecastTime} · ${validationDescription}`,
    }
  }

  const getSimulationRulPoints = (
    selector: (estimate: SimulationEstimate) => number,
  ): TimePoint[] => {
    if (
      typeof simulatorIntervalSeconds !== 'number'
      || !Number.isFinite(simulatorIntervalSeconds)
      || simulatorIntervalSeconds <= 0
    ) {
      return []
    }
    return sortTimePoints(visibleTelemetry.flatMap((reading) => {
      const estimate = reading.simulation_estimate
      if (reading.data_source !== 'simulated' || estimate?.source !== 'simulator') return []
      const value = convertRulEstimateToHours(
        selector(estimate),
        'cycles',
        simulatorIntervalSeconds,
      )
      return value === null ? [] : [{ timestamp: reading.timestamp, value }]
    }))
  }

  const runAction = async (action: () => Promise<void>, successMessage: string) => {
    setActionBusy(true)
    setError(null)
    setNotice(null)
    try {
      await action()
      await refreshStatus()
      setNotice(successMessage)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'The requested operation failed.')
    } finally {
      setActionBusy(false)
    }
  }

  const simulatorAction = (
    action: 'start' | 'stop' | 'pause' | 'resume' | 'restart',
  ) => runAction(async () => {
    await fetchJson(`/api/simulator/${action}?machine_id=${encodeURIComponent(selectedMachineId)}`, {
      method: 'POST',
    })
  }, `Simulator ${action} request completed for ${selectedMachineId}.`)

  const simulatorAllAction = (action: 'start' | 'stop') => runAction(async () => {
    await fetchJson(`/api/simulator/${action}`, { method: 'POST' })
  }, `Simulator ${action} request completed for all machines.`)

  const updateScenario = () => runAction(async () => {
    await fetchJson('/api/simulator/scenario', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ machine_id: selectedMachineId, scenario: scenarioInput }),
    })
  }, `Scenario updated for ${selectedMachineId}.`)

  const updateSensorInterval = () => runAction(async () => {
    await fetchJson('/api/simulator/interval', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ interval_seconds: Number(sensorIntervalInput) }),
    })
  }, 'Simulator publication interval updated.')

  const updatePredictionInterval = () => runAction(async () => {
    const status = await fetchJson<SchedulerStatus>('/api/streaming/prediction-interval', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ interval_seconds: Number(predictionIntervalInput) }),
    })
    setScheduler(status)
  }, 'Prediction interval updated.')

  const updateAlertConfiguration = () => runAction(async () => {
    if (!alertConfig) throw new Error('Alert settings are not loaded yet.')
    const failureProbability = Number(alertThresholds.failureProbability)
    const temperatureMax = alertThresholds.temperatureMax.trim() === ''
      ? null
      : Number(alertThresholds.temperatureMax)
    const vibrationMax = alertThresholds.vibrationMax.trim() === ''
      ? null
      : Number(alertThresholds.vibrationMax)
    if (
      !Number.isFinite(failureProbability)
      || (temperatureMax !== null && !Number.isFinite(temperatureMax))
      || (vibrationMax !== null && !Number.isFinite(vibrationMax))
    ) {
      throw new Error('Enter finite numeric alert thresholds.')
    }
    const updated = await fetchJson<AlertConfiguration>('/api/alerts/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...alertConfig,
        failure_probability_threshold: failureProbability,
        temperature_max_c: temperatureMax,
        vibration_max_mm_s: vibrationMax,
      }),
    })
    setAlertConfig(updated)
  }, 'Alert settings updated for this backend session.')

  const updateAlertStatus = (alertId: number, action: 'acknowledge' | 'resolve') => runAction(async () => {
    const updated = await fetchJson<MachineAlert>(`/api/alerts/${alertId}/${action}`, {
      method: 'POST',
    })
    setAlerts((previous) => [
      updated,
      ...previous.filter((alert) => alert.id !== updated.id),
    ].sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at)))
  }, `Alert ${action === 'acknowledge' ? 'acknowledged' : 'resolved'}.`)

  const createBackup = async () => {
    setActionBusy(true)
    setError(null)
    setNotice(null)
    try {
      const result = await fetchJson<{ filename: string }>('/api/storage/backup', { method: 'POST' })
      setNotice(`Database backup created: ${result.filename}`)
      await refreshStatus()
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Database backup failed.')
    } finally {
      setActionBusy(false)
    }
  }

  const stateLabel = (machine: Machine | undefined) => {
    if (!machine) return 'Unknown'
    const reading = liveReadings[machine.machine_id] ?? machine.latest_reading
    if (!reading) return 'Waiting for data'
    const receipt = readingReceipts[machine.machine_id]
    const key = `${reading.sequence_number}:${reading.timestamp}`
    return isReadingStale(receipt?.key === key ? receipt.receivedAt : undefined, now)
      ? 'Stale'
      : machine.state
  }

  return (
    <section className="live-monitoring-section" aria-labelledby="live-monitoring-title">
      <div className="live-monitoring-heading">
        <div>
          <p className="eyebrow">Continuous monitoring</p>
          <h2 id="live-monitoring-title">Live Machine Monitoring</h2>
          <p>Sensor ingestion and advisory predictions run independently. Unsupported model outputs are shown as unavailable.</p>
        </div>
        <div className="live-monitoring-status-group">
          <div className={`live-connection ${socketStatus}`} role="status">
            <span aria-hidden="true" />
            Dashboard stream: {socketStatus}
          </div>
          <div
            className={`live-data-source${latestReading?.data_source === 'simulated' ? ' simulated' : ''}`}
            role="status"
            aria-label={`Selected machine data source: ${sourceLabel}`}
          >
            <span aria-hidden="true" />
            {sourceLabel}
          </div>
        </div>
      </div>

      {error && <p className="live-message error" role="alert">{error}</p>}
      {notice && <p className="live-message success" role="status">{notice}</p>}

      <div className="live-machine-overview" aria-label="Registered machines">
        {MACHINE_IDS.map((machineId) => {
          const machine = machines.find((item) => item.machine_id === machineId)
          const reading = liveReadings[machineId] ?? machine?.latest_reading ?? null
          const state = stateLabel(machine)
          const runStartedAt = machine?.current_run_started_at
            ? Date.parse(machine.current_run_started_at)
            : Number.NaN
          const currentRunSeconds = Number.isFinite(runStartedAt)
            ? Math.max(0, (now - runStartedAt) / 1000)
            : 0
          const totalRuntimeSeconds = (machine?.cumulative_runtime_seconds ?? 0) + currentRunSeconds
          return (
            <button
              type="button"
              key={machineId}
              className={`live-machine-card${selectedMachineId === machineId ? ' selected' : ''}`}
              onClick={() => setSelectedMachineId(machineId)}
              aria-pressed={selectedMachineId === machineId}
            >
              <span className="live-machine-card-top">
                <strong>{MACHINE_LABELS[machineId] ?? machine?.name ?? machineId}</strong>
                <span className={`live-state ${state.toLowerCase().replaceAll(' ', '-')}`}>{state}</span>
              </span>
              <span>
                {machineId} · {MACHINE_LABELS[machineId] ?? machine?.equipment_type ?? 'Equipment'}
                {' '}· {machine?.location ?? 'Location unavailable'}
              </span>
              <span>AI4I type {machine?.machine_type ?? '—'} · {machine?.scenario ?? 'normal'}</span>
              <small>
                {reading
                  ? `Last reading ${new Date(reading.timestamp).toLocaleTimeString()}`
                  : 'No sensor reading received yet'}
              </small>
              <small className="live-machine-runtime">
                <span>Current run</span>
                <strong>{Number.isFinite(runStartedAt) ? formatRuntime(currentRunSeconds) : 'Not running'}</strong>
              </small>
              <small className="live-machine-runtime">
                <span>Total runtime</span>
                <strong>{machine ? formatRuntime(totalRuntimeSeconds) : 'Unavailable'}</strong>
              </small>
            </button>
          )
        })}
      </div>

      <div className="live-control-grid">
        <div className="panel live-controls">
          <div className="panel-header">
            <div>
              <h3>Machine controls</h3>
              <p className="panel-subtitle">Controls affect simulated machines only; they do not control real equipment.</p>
            </div>
            <div className="live-machine-picker">
              <label htmlFor="live-monitoring-machine">Machine</label>
              <div className="live-machine-select-shell">
                <svg className="live-machine-select-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <rect x="3.5" y="3.5" width="13" height="13" rx="2.5" />
                  <path d="M7 7h6M7 10h6M7 13h3" />
                </svg>
                <select
                  id="live-monitoring-machine"
                  className="live-machine-select"
                  value={selectedMachineId}
                  onChange={(event) => setSelectedMachineId(event.target.value)}
                >
                  {MACHINE_IDS.map((machineId) => <option key={machineId} value={machineId}>{machineId}</option>)}
                </select>
                <svg className="live-machine-select-chevron" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <path d="m6 8 4 4 4-4" />
                </svg>
              </div>
            </div>
          </div>
          <div className="live-button-row">
            {(['start', 'pause', 'resume', 'stop'] as const).map((action) => (
              <button
                key={action}
                type="button"
                className={action === 'start' ? 'primary-button' : 'secondary-button'}
                disabled={actionBusy}
                onClick={() => void simulatorAction(action)}
              >
                {action[0].toUpperCase() + action.slice(1)}
              </button>
            ))}
            {!LIVE_SIMULATOR_RESTART_DISABLED && (
              <button
                type="button"
                className="secondary-button"
                disabled={actionBusy}
                onClick={() => void simulatorAction('restart')}
              >
                Restart
              </button>
            )}
          </div>
          <div className="live-button-row">
            <button
              type="button"
              className="primary-button"
              disabled={actionBusy}
              onClick={() => void simulatorAllAction('start')}
            >
              Start all machines
            </button>
            <button
              type="button"
              className="secondary-button"
              disabled={actionBusy}
              onClick={() => void simulatorAllAction('stop')}
            >
              Stop all machines
            </button>
          </div>
          <div className="live-form-grid">
            <label>
              Scenario
              <select
                value={scenarioInput}
                onChange={(event) => setScenarioInputs((previous) => ({
                  ...previous,
                  [selectedMachineId]: event.target.value,
                }))}
              >
                {SCENARIOS.map((scenario) => <option key={scenario} value={scenario}>{scenario.replaceAll('_', ' ')}</option>)}
              </select>
            </label>
            <button className="secondary-button" type="button" disabled={actionBusy} onClick={() => void updateScenario()}>
              Apply scenario
            </button>
            <label>
              Sensor interval (seconds)
              <input
                type="number"
                min="0.1"
                max="3600"
                step="0.1"
                value={sensorIntervalInput}
                onChange={(event) => setSensorIntervalInput(event.target.value)}
              />
            </label>
            <button className="secondary-button" type="button" disabled={actionBusy} onClick={() => void updateSensorInterval()}>
              Update sensor interval
            </button>
            <label>
              Prediction interval (seconds)
              <input
                type="number"
                min="0.1"
                max="3600"
                step="0.1"
                value={predictionIntervalInput}
                onChange={(event) => setPredictionIntervalInput(event.target.value)}
              />
            </label>
            <button className="secondary-button" type="button" disabled={actionBusy} onClick={() => void updatePredictionInterval()}>
              Update prediction interval
            </button>
          </div>
        </div>

        <div className="panel live-capability-panel">
          <div className="panel-header">
            <div>
              <h3>Prediction capability</h3>
              <p className="panel-subtitle">Model-dependent outputs fail closed when no compatible artifact exists.</p>
            </div>
          </div>
          <ul className="live-capability-list">
            {([
              ['Failure prediction', capabilities?.failure_prediction],
              ['Future failure probability', capabilities?.future_failure_forecast],
              ['Sensor forecasting', capabilities?.forecasting],
              ['Remaining useful life', capabilities?.rul],
            ] as const).map(([label, capability]) => (
              <li key={label}>
                <span>{label}</span>
                <strong className={capability?.available ? 'available' : 'unavailable'}>
                  {capability?.status === 'unsupported'
                    ? 'unavailable'
                    : capability?.status ?? 'checking'}
                </strong>
                <small>{getCapabilityDescription(capability)}</small>
              </li>
            ))}
          </ul>
          <p className="model-safety-note">
            Predictions are advisory and are not confirmed equipment failures.
          </p>
        </div>
      </div>

      <div className="live-readings-panel panel">
        <div className="panel-header">
          <div>
            <h3>{selectedMachineId} sensor readings</h3>
            <p className="panel-subtitle">
              {latestReading
                ? `${latestReading.operating_status} · ${new Date(latestReading.timestamp).toLocaleString()}`
                : 'Start the simulator or connect an approved sensor gateway to receive readings.'}
            </p>
          </div>
          <label>
            Historical range
            <select
              value={selectedRangeMinutes}
              onChange={(event) => setSelectedRangeMinutes(Number(event.target.value))}
            >
              <option value={15}>Last 15 minutes</option>
              <option value={60}>Last hour</option>
              <option value={1440}>Last 24 hours</option>
            </select>
          </label>
        </div>
        <div className="live-reading-grid">
          {([
            ['Temperature', 'temperature_c', '°C'],
            ['Vibration', 'vibration_mm_s', 'mm/s'],
            ['Pressure', 'pressure_bar', 'bar'],
            ['Rotational speed', 'rotational_speed_rpm', 'rpm'],
            ['Torque', 'torque_nm', 'Nm'],
            ['Electrical current', 'current_a', 'A'],
          ] as const).map(([label, field, unit]) => (
            <div className="live-reading-value" key={field}>
              <span>{label}</span>
              <strong>
                {latestReading?.sensor_values[field] == null
                  ? '—'
                  : latestReading.sensor_values[field]?.toFixed(2)}
                <small>{latestReading?.sensor_values[field] == null ? '' : ` ${unit}`}</small>
              </strong>
            </div>
          ))}
        </div>
        {latestReading?.model_features && (
          <details className="live-model-inputs rolling-analysis">
            <summary>
              <span className="live-model-input-heading">
                <strong>Model input measurements</strong>
                <small>Values supplied to the active model</small>
              </span>
              <span className="live-model-input-count">
                {Object.keys(latestReading.model_features).length} features
              </span>
            </summary>
            <dl className="live-model-feature-grid">
              {Object.entries(latestReading.model_features).map(([name, value]) => (
                <div className="live-model-feature" key={name}>
                  <dt>{name}</dt>
                  <dd>{typeof value === 'number' ? value.toLocaleString(undefined, { maximumFractionDigits: 3 }) : value}
                    {latestReading.units?.[name] ? ` ${latestReading.units[name]}` : ''}
                  </dd>
                </div>
              ))}
            </dl>
          </details>
        )}
        {selectedRollingSummary && (
          <details className="live-model-inputs rolling-summary">
            <summary>
              <span className="live-rolling-heading">
                <strong>Rolling analysis</strong>
                <small>Recent sensor trends and value ranges</small>
              </span>
              <span className="live-rolling-count">
                {selectedRollingSummary.window_sample_count} of{' '}
                {selectedRollingSummary.rolling_window_readings} readings
              </span>
            </summary>
            <dl className="live-rolling-summary-grid">
              {Object.entries(selectedRollingSummary.sensors).map(([fieldName, metric]) => {
                const label = SENSOR_LABELS[fieldName as keyof SensorValues] ?? fieldName.replaceAll('_', ' ')
                const unit = latestReading?.units?.[fieldName] ?? ''
                const rate = metric.trend_per_second === null
                  ? '—'
                  : `${metric.trend_per_second.toFixed(4)}${unit ? ` ${unit}` : ''}/s`
                return (
                  <div className="live-rolling-summary-item" key={fieldName}>
                    <dt>
                      <span>{label}</span>
                      <small>{metric.trend.replaceAll('_', ' ')}</small>
                    </dt>
                    <dd>
                      <div className="live-rolling-stat">
                        <strong>
                          {metric.average.toFixed(2)}
                          {unit ? ` ${unit}` : ''}
                        </strong>
                        <span>
                          {metric.minimum.toFixed(2)}–{metric.maximum.toFixed(2)}
                          {unit ? ` ${unit}` : ''}
                        </span>
                      </div>
                      <small>Rate {rate}</small>
                    </dd>
                  </div>
                )
              })}
            </dl>
          </details>
        )}
      </div>

      <section className="panel live-operating-limits" aria-labelledby="live-operating-limits-heading">
        <div className="panel-header">
          <div>
            <h3 id="live-operating-limits-heading">Machine capacity and operating ranges</h3>
            <p className="panel-subtitle">
              {operatingLimits
                ? `${operatingLimits.equipmentType} · Example capacity ${operatingLimits.exampleCapacityKw} kW · ${operatingLimits.ratedSpecification}`
                : `No example range profile matches ${selectedMachine?.equipment_type ?? 'the selected equipment type'}; no limits have been applied.`}
            </p>
          </div>
        </div>
        <p className="live-limit-disclaimer">
          Illustrative reference ranges only—not certified safety limits. Confirm against the specific machine manufacturer’s specifications.
          The built-in simulator is configured to demonstrate these ranges; real equipment must be checked against its own specifications.
          These indicators do not alter ML predictions or trigger safety controls.
        </p>
        {operatingLimits && (
          <>
            {latestReading
              && typeof latestReading.sensor_values.power_kw === 'number'
              && Number.isFinite(latestReading.sensor_values.power_kw) && (
              <p className="live-capacity-reading">
                Latest power: <strong>{latestReading.sensor_values.power_kw.toFixed(2)} kW</strong>
                {' '}({(latestReading.sensor_values.power_kw / operatingLimits.exampleCapacityKw * 100).toFixed(1)}% of the example rated capacity)
              </p>
            )}
            <div className="live-limit-table-scroll">
              <table className="live-limit-table">
                <thead>
                  <tr>
                    <th scope="col">Measurement</th>
                    <th scope="col">Normal</th>
                    <th scope="col">Manageable</th>
                    <th scope="col">Highly risky</th>
                    <th scope="col">Latest reading</th>
                    <th scope="col">Indicator</th>
                  </tr>
                </thead>
                <tbody>
                  {operatingLimits.measurements.map((measurement) => {
                    const statusLabel = {
                      normal: 'Normal',
                      manageable: 'Manageable',
                      highly_risky: 'Highly risky',
                      outside_reference: 'Outside listed bands',
                      not_measured: latestReading ? 'Not measured' : 'Awaiting reading',
                    }[measurement.status]
                    const readingLabel = measurement.sensor === null
                      ? 'Not provided by telemetry'
                      : measurement.value === null
                        ? latestReading ? 'No value in reading' : 'Awaiting reading'
                        : `${measurement.value.toFixed(2)} ${measurement.unit}`
                    return (
                      <tr key={measurement.name}>
                        <th scope="row">{measurement.name}</th>
                        <td>{measurement.normal.label} {measurement.unit}</td>
                        <td>{measurement.manageable.label} {measurement.unit}</td>
                        <td>{measurement.highlyRisky.label} {measurement.unit}</td>
                        <td>{readingLabel}</td>
                        <td>
                          <span className={`live-limit-status ${measurement.status}`}>
                            {statusLabel}
                          </span>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <div className="live-chart-toolbar">
        <div>
          <h3>Live trends</h3>
          <p className="panel-subtitle">Current sensor readings and future failure probability for the selected machine.</p>
        </div>
        <div className="live-chart-actions">
          <a className="secondary-button live-export-link" href={apiUrl('/api/streaming/predictions/export.csv')}>
            Export prediction history
          </a>
        </div>
      </div>
      <div className="live-chart-grid">
        <TimeSeriesChart
          title={primaryForecastHorizon
            ? `Future failure probability · within ${primaryForecastHorizon}`
            : 'Future failure probability'}
          unit="probability"
          points={primaryForecastModel ? getFutureForecastPoints(primaryForecastModel.experiment_id) : []}
          timeWindow={chartTimeWindow}
          gapThresholdMs={predictionGapThresholdMs}
          description={primaryForecastModel
            ? `${primaryForecastModel.algorithm.replaceAll('_', ' ')} model · per-reading estimate for this horizon; advisory, not an observed failure.`
            : 'No validated model is loaded for a future failure forecast.'}
          emptyMessage={primaryForecastModel
            ? 'Waiting for the next compatible sensor reading to generate a forecast.'
            : 'No validated future-failure model is loaded.'}
        />
        {futureForecastModels.slice(1).map((forecastModel) => (
          <TimeSeriesChart
            key={forecastModel.experiment_id}
            title={`Future failure within ${forecastModel.horizon} ${forecastModel.unit} · dataset ${forecastModel.dataset_id}`}
            unit="probability"
            points={getFutureForecastPoints(forecastModel.experiment_id)}
            timeWindow={chartTimeWindow}
            gapThresholdMs={predictionGapThresholdMs}
            description="Model-estimated chance of a recorded failure event within the displayed horizon."
            emptyMessage="The validated horizon model is loaded, but no compatible completed forecast has been recorded for this range."
          />
        ))}
        <TimeSeriesChart
          title="Temperature"
          unit="°C"
          points={getSensorPoints('temperature_c')}
          forecastPoints={getSensorForecastChartDetails('temperature_c')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('temperature_c')?.description}
          emptyMessage="No temperature readings in this range."
        />
        <TimeSeriesChart
          title="Vibration"
          unit="mm/s"
          points={getSensorPoints('vibration_mm_s')}
          forecastPoints={getSensorForecastChartDetails('vibration_mm_s')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('vibration_mm_s')?.description}
          emptyMessage="No vibration readings in this range."
        />
        <TimeSeriesChart
          title="Pressure"
          unit="bar"
          points={getSensorPoints('pressure_bar')}
          forecastPoints={getSensorForecastChartDetails('pressure_bar')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('pressure_bar')?.description}
          emptyMessage="No pressure readings in this range."
        />
        <TimeSeriesChart
          title="Rotational speed"
          unit="rpm"
          points={getSensorPoints('rotational_speed_rpm')}
          forecastPoints={getSensorForecastChartDetails('rotational_speed_rpm')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('rotational_speed_rpm')?.description}
          emptyMessage="No speed readings in this range."
        />
        <TimeSeriesChart
          title="Torque"
          unit="Nm"
          points={getSensorPoints('torque_nm')}
          forecastPoints={getSensorForecastChartDetails('torque_nm')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('torque_nm')?.description}
          emptyMessage="No torque readings in this range."
        />
        <TimeSeriesChart
          title="Electrical current"
          unit="A"
          points={getSensorPoints('current_a')}
          forecastPoints={getSensorForecastChartDetails('current_a')?.forecastPoints}
          gapThresholdMs={sensorGapThresholdMs}
          timeWindow={chartTimeWindow}
          description={getSensorForecastChartDetails('current_a')?.description}
          emptyMessage="No current readings in this range."
        />
        {additionalSensorForecasts.length > 0
          ? additionalSensorForecasts.map(([sensorName]) => {
            const field = sensorName as keyof SensorValues
            const label = SENSOR_LABELS[field] ?? sensorName.replaceAll('_', ' ')
            const forecast = completedSensorForecastByField.get(field)?.forecast
            const chartDetails = getSensorForecastChartDetails(field)
            return (
              <TimeSeriesChart
                key={`forecast-${sensorName}`}
                title={label}
                unit={forecast?.unit ?? latestReading?.units?.[sensorName] ?? ''}
                points={getSensorPoints(field)}
                forecastPoints={chartDetails?.forecastPoints}
                timeWindow={chartTimeWindow}
                gapThresholdMs={sensorGapThresholdMs}
                description={chartDetails?.description}
                emptyMessage={`No ${label.toLowerCase()} readings in this range.`}
              />
            )
          })
          : completedSensorForecasts.length === 0 && (
            <article className="live-chart-card">
              <h4>Future sensor forecast</h4>
              <p className="live-chart-empty">
                {latestPrediction?.forecasting.reason
                  ?? capabilities?.forecasting.reason
                  ?? 'Waiting for enough recent readings to validate a sensor trend.'}
              </p>
            </article>
          )}
        <TimeSeriesChart
          title="Remaining useful life"
          badge={latestPrediction?.rul.method === 'linear_health_degradation'
            ? 'Health-index estimate'
            : capabilities?.rul.available
              || latestPrediction?.rul.method === 'validated_simulated_run_to_failure_model'
              ? 'Trained ML model'
              : 'Model unavailable'}
          unit="hours"
          points={getRulPoints()}
          timeWindow={chartTimeWindow}
          gapThresholdMs={predictionGapThresholdMs}
          description={latestPrediction?.rul.method === 'linear_health_degradation'
            ? 'Estimated from the relative Health Index trend; this is not a trained RUL model. Advisory only.'
            : capabilities?.rul.available
              || latestPrediction?.rul.method === 'validated_simulated_run_to_failure_model'
              ? 'Cycle estimates are converted to hours using the telemetry sampling interval. Trained on generated run-to-failure data; advisory and not validated on real equipment.'
              : 'No compatible trained RUL model is available. Historical points may be prior Health Index estimates; simulator-only remaining life is shown separately.'}
          emptyMessage={capabilities?.rul.available
            ? 'RUL history is unavailable or cannot be converted to hours without a valid telemetry sampling interval.'
            : capabilities?.rul.reason
              ?? 'Generate and validate a compatible run-to-failure RUL model to enable live estimates.'}
        />
        <TimeSeriesChart
          title="Simulator-only remaining life"
          badge="Simulator heuristic"
          unit="hours"
          points={getSimulationRulPoints((estimate) => estimate.remaining_useful_life_cycles)}
          timeWindow={chartTimeWindow}
          gapThresholdMs={simulatorGapThresholdMs}
          description="Converted to hours using the configured simulator interval; calculated from simulated wear and scenario state, not a trained model or real-equipment estimate."
          emptyMessage="Only generated for simulator readings with a valid interval; this is not a trained RUL model."
        />
      </div>

      <div className="live-alert-grid">
        <section className="panel live-alert-panel" aria-labelledby="live-alert-heading">
          <div className="panel-header">
            <div>
              <h3 id="live-alert-heading">Machine alerts</h3>
              <p className="panel-subtitle">Advisory events are deduplicated until resolved. Diagnostic windows are retained according to the configured policy.</p>
            </div>
          </div>
          {alerts.length === 0 ? (
            <p className="live-chart-empty">No machine alerts have been recorded.</p>
          ) : (
            <ul className="live-alert-list">
              {alerts.slice(0, 20).map((alert) => (
                <li key={alert.id}>
                  <div className="live-alert-copy">
                    <div className="live-alert-title">
                      <strong>{alert.machine_id} · {alert.category.replaceAll('_', ' ')}</strong>
                      <span className={`live-alert-status ${alert.status}`}>{alert.status}</span>
                    </div>
                    <p>{alert.reason}</p>
                    <small>{new Date(alert.created_at).toLocaleString()}</small>
                  </div>
                  {alert.status !== 'resolved' && (
                    <div className="live-alert-actions">
                      {alert.status === 'open' && (
                        <button
                          type="button"
                          className="secondary-button"
                          disabled={actionBusy}
                          onClick={() => void updateAlertStatus(alert.id, 'acknowledge')}
                        >
                          Acknowledge
                        </button>
                      )}
                      <button
                        type="button"
                        className="secondary-button"
                        disabled={actionBusy}
                        onClick={() => void updateAlertStatus(alert.id, 'resolve')}
                      >
                        Resolve
                      </button>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel live-alert-config" aria-labelledby="live-alert-config-heading">
          <div className="panel-header">
            <div>
              <h3 id="live-alert-config-heading">Alert thresholds</h3>
              <p className="panel-subtitle">Sensor thresholds are optional until you set site-specific limits. Model thresholds apply only to compatible outputs.</p>
            </div>
          </div>
          <div className="live-alert-config-fields">
            <label>
              Advisory failure probability
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={alertThresholds.failureProbability}
                onChange={(event) => setAlertThresholds((previous) => ({
                  ...previous,
                  failureProbability: event.target.value,
                }))}
              />
            </label>
            <label>
              Temperature maximum (°C, optional)
              <input
                type="number"
                step="0.1"
                value={alertThresholds.temperatureMax}
                onChange={(event) => setAlertThresholds((previous) => ({
                  ...previous,
                  temperatureMax: event.target.value,
                }))}
              />
            </label>
            <label>
              Vibration maximum (mm/s, optional)
              <input
                type="number"
                min="0"
                step="0.1"
                value={alertThresholds.vibrationMax}
                onChange={(event) => setAlertThresholds((previous) => ({
                  ...previous,
                  vibrationMax: event.target.value,
                }))}
              />
            </label>
            <button
              type="button"
              className="primary-button"
              disabled={actionBusy || alertConfig === null}
              onClick={() => void updateAlertConfiguration()}
            >
              Save alert settings
            </button>
          </div>
          {alertConfig && (
            <p className="live-alert-retention">
              Diagnostic capture: {alertConfig.diagnostic_pre_event_seconds}s before and {alertConfig.diagnostic_post_event_seconds}s after · retained {alertConfig.diagnostic_retention_days} days.
            </p>
          )}
        </section>
      </div>

      <div className="live-bottom-grid">
        <section className="panel live-prediction-summary" aria-labelledby="live-prediction-heading">
          <div className="panel-header">
            <div>
              <h3 id="live-prediction-heading">Latest scheduled prediction</h3>
              <p className="panel-subtitle">
                Scheduler {scheduler?.running ? 'running' : 'stopped'} · every {scheduler?.interval_seconds ?? '—'} seconds
              </p>
            </div>
          </div>
          {latestPrediction ? (
            <>
              <p className="live-prediction-status">
                Status: <strong>{latestPrediction.prediction_status}</strong>
                {latestPrediction.failure_prediction.risk_category
                  && ` · ${latestPrediction.failure_prediction.risk_category} risk`}
              </p>
              {latestHealth && (
                <div className="live-health-summary" aria-label="Machine Health Index">
                  <strong>Machine Health Index</strong>
                  <p>
                    {latestHealth.health_index === null
                      ? latestHealth.status === 'calibrating'
                        ? 'Calibrating initial reference'
                        : 'Unavailable'
                      : `${latestHealth.health_index.toFixed(1)}%`}
                    {' · '}
                    {latestHealth.degradation_trend.replaceAll('_', ' ')}
                  </p>
                  <small>
                    {latestHealth.reliability.replaceAll('_', ' ')} ·{' '}
                    {latestHealth.baseline_readings} baseline readings
                  </small>
                  {latestHealth.reason && <small>{latestHealth.reason}</small>}
                  {latestHealth.degradation_rate !== null && (
                    <small>
                      Degradation rate: {latestHealth.degradation_rate.toFixed(4)}%/s
                      {latestHealth.degradation_rate_change !== null
                        ? ` · rate change ${latestHealth.degradation_rate_change.toFixed(4)}%/s`
                        : ''}
                    </small>
                  )}
                </div>
              )}
              <p>
                Current failure-label classification probability:{' '}
                <strong>
                  {latestPrediction.failure_prediction.probability === null
                    ? 'Unavailable'
                    : `${(latestPrediction.failure_prediction.probability * 100).toFixed(1)}%`}
                </strong>
              </p>
              {latestPrediction.failure_prediction.reason && (
                <p className="live-chart-empty">{latestPrediction.failure_prediction.reason}</p>
              )}
              {latestPrediction.future_failure_forecasts?.length ? (
                <div className="live-future-forecast-list" aria-label="Future failure probability forecasts">
                  <strong>Trained future-horizon forecasts</strong>
                  {latestPrediction.future_failure_forecasts.map((forecast) => (
                    <p key={`${forecast.experiment_id}-${forecast.horizon}-${forecast.horizon_unit}`}>
                      Within {forecast.horizon} {forecast.horizon_unit}:{' '}
                      <strong>
                        {forecast.probability === null
                          ? 'Unavailable'
                          : `${(forecast.probability * 100).toFixed(1)}%`}
                      </strong>
                      {forecast.risk_category ? ` · ${forecast.risk_category} risk` : ''}
                      {forecast.status !== 'completed' && forecast.reason ? ` · ${forecast.reason}` : ''}
                    </p>
                  ))}
                </div>
              ) : capabilities?.future_failure_forecast?.available ? null : (
                <p className="live-chart-empty">
                  Future failure probability is unavailable: {capabilities?.future_failure_forecast?.reason
                    ?? 'no validated horizon model is loaded.'}
                </p>
              )}
              <small>Evaluated {new Date(latestPrediction.prediction_timestamp).toLocaleString()}</small>
            </>
          ) : (
            <p className="live-chart-empty">Waiting for the next eligible sensor reading.</p>
          )}
          {latestReading?.simulation_estimate?.source === 'simulator' && (
            <div className="live-simulation-estimate" aria-label="Simulator-only estimates">
              <strong>Simulator-only remaining-life estimate</strong>
              <p>
                Simulated remaining useful life:{' '}
                <strong>{latestReading.simulation_estimate.remaining_useful_life_cycles} cycles</strong>
              </p>
              <small>Derived from simulated wear and scenario state; not a trained RUL model.</small>
            </div>
          )}
          <div className="live-simulator-training" aria-label="Live simulator model training">
            <p>
              Train the live RUL model from built-in simulator histories. Uploaded Operations
              Dashboard datasets are not used.
            </p>
            <button
              type="button"
              className="secondary-button"
              disabled={actionBusy}
              onClick={() => void runAction(async () => {
                const result = await fetchJson<{
                  training: { status?: string }
                }>('/api/simulator/rul/train', { method: 'POST' })
                if (result.training?.status !== 'completed') {
                  throw new Error('Simulator RUL training did not complete successfully.')
                }
              }, 'Live simulator RUL model trained and refreshed.')}
            >
              Train live simulator RUL model
            </button>
            <p>
              Train the live failure classifier from simulator histories. It is activated only
              when validation beats its prevalence baseline; Operations models are not used.
            </p>
            <button
              type="button"
              className="secondary-button"
              disabled={actionBusy}
              onClick={() => void runAction(async () => {
                const result = await fetchJson<{
                  training: {
                    status?: string
                    quality_gate?: { passed?: boolean }
                  }
                }>('/api/simulator/failure-classifier/train', { method: 'POST' })
                if (
                  result.training?.status !== 'completed'
                  || result.training.quality_gate?.passed !== true
                ) {
                  throw new Error('Simulator classifier did not pass its validation quality gate.')
                }
              }, 'Live simulator failure classifier passed validation and refreshed.')}
            >
              Train live simulator failure classifier
            </button>
          </div>
        </section>

        <section className="panel live-storage-panel" aria-labelledby="live-storage-heading">
          <div className="panel-header">
            <div>
              <h3 id="live-storage-heading">Storage health</h3>
              <p className="panel-subtitle">Database records and persistent files are reported separately from volume usage.</p>
            </div>
          </div>
          <div className="live-storage-grid">
            <span>Database<strong>{formatBytes(storage?.database_size_bytes ?? NaN)}</strong></span>
            <span>Raw buffer<strong>{formatBytes(storage?.raw_buffer_size_bytes ?? NaN)}</strong></span>
            <span>Aggregates<strong>{formatBytes(storage?.aggregated_sensor_size_bytes ?? NaN)}</strong></span>
            <span>Prediction history<strong>{formatBytes(storage?.prediction_history_size_bytes ?? NaN)}</strong></span>
            <span>Health history<strong>{formatBytes(storage?.health_history_size_bytes ?? NaN)}</strong></span>
            <span>Diagnostic data<strong>{formatBytes(storage?.diagnostic_data_size_bytes ?? NaN)}</strong></span>
            <span>Persistent files<strong>{formatBytes(storage?.additional_file_storage_size_bytes ?? NaN)}</strong></span>
            <span>Volume used<strong>{formatBytes(storage?.disk_used_bytes ?? NaN)}</strong></span>
            <span>Volume capacity<strong>{formatBytes(storage?.disk_total_bytes ?? NaN)}</strong></span>
            <span>Available disk<strong>{formatBytes(storage?.available_disk_bytes ?? NaN)}</strong></span>
            <span>Saved predictions<strong>{storage?.prediction_history_records ?? '—'}</strong></span>
            <span>Saved health observations<strong>{storage?.health_history_records ?? '—'}</strong></span>
          </div>
          <details className="live-storage-breakdown">
            <summary>Persistent file breakdown</summary>
            <div className="live-storage-grid">
              <span>Uploads<strong>{formatBytes(storage?.uploaded_files_size_bytes ?? NaN)}</strong></span>
              <span>Models and artifacts<strong>{formatBytes(storage?.artifacts_size_bytes ?? NaN)}</strong></span>
              <span>Reports<strong>{formatBytes(storage?.reports_size_bytes ?? NaN)}</strong></span>
              <span>Backups<strong>{formatBytes(storage?.backups_size_bytes ?? NaN)}</strong></span>
              <span>Drift feed<strong>{formatBytes(storage?.drift_feed_size_bytes ?? NaN)}</strong></span>
            </div>
          </details>
          {storage?.disk_space_warning && (
            <p className="live-message error" role="alert">
              Available disk space is below the {formatBytes(storage.low_disk_warning_threshold_bytes)} warning threshold.
            </p>
          )}
          {!LIVE_BACKUPS_DISABLED && (
            <button type="button" className="secondary-button" disabled={actionBusy} onClick={() => void createBackup()}>
              Create database backup
            </button>
          )}
        </section>
      </div>
    </section>
  )
}
