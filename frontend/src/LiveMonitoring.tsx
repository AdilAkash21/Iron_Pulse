import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  filterByTimeRange,
  formatBytes,
  sortTimePoints,
  type TimePoint,
} from './liveMonitoringUtils'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
  || 'https://ironpulse-production-a506cf20.up.railway.app'
)
const MACHINE_IDS = ['MACHINE_001', 'MACHINE_002', 'MACHINE_003']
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
  temperature_c: number
  vibration_mm_s: number
  pressure_bar: number
  rotational_speed_rpm: number
  torque_nm: number
  current_a: number
}

type Telemetry = {
  machine_id: string
  timestamp: string
  sequence_number: number
  data_source: string
  operating_status: string
  sensor_values: SensorValues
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
  latest_reading: Telemetry | null
}

type Prediction = {
  machine_id: string
  prediction_timestamp: string
  prediction_status: string
  failure_prediction: {
    probability: number | null
    risk_category: string | null
    reason?: string
  }
  anomaly_detection: {
    score: number | null
    status: string
    reason?: string
  }
  forecasting: {
    forecast: number | null
    status: string
    reason?: string
  }
  rul: {
    estimate: number | null
    unit?: string | null
    status: string
    reason?: string
  }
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

type StorageStatus = {
  database_size_bytes: number
  raw_buffer_size_bytes: number
  raw_buffer_readings: number
  aggregated_sensor_size_bytes: number
  prediction_history_size_bytes: number
  prediction_history_records: number
  diagnostic_data_size_bytes: number
  available_disk_bytes: number
  disk_space_warning: boolean
}

type Capability = {
  available: boolean
  status: string
  reason: string | null
}

type PredictionCapabilities = {
  failure_prediction: Capability
  anomaly_detection: Capability
  forecasting: Capability
  rul: Capability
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
  emptyMessage,
}: {
  title: string
  unit: string
  points: TimePoint[]
  emptyMessage: string
}) {
  const values = points.filter((point): point is { timestamp: string; value: number } => (
    point.value !== null && Number.isFinite(point.value)
  ))
  if (values.length === 0) {
    return (
      <article className="live-chart-card">
        <h4>{title}</h4>
        <p className="live-chart-empty">{emptyMessage}</p>
      </article>
    )
  }

  const width = 640
  const height = 190
  const margin = { top: 16, right: 18, bottom: 36, left: 52 }
  const plotWidth = width - margin.left - margin.right
  const plotHeight = height - margin.top - margin.bottom
  const minValue = Math.min(...values.map((point) => point.value))
  const maxValue = Math.max(...values.map((point) => point.value))
  const span = maxValue - minValue || Math.max(Math.abs(maxValue) * 0.05, 1)
  const firstTime = Date.parse(values[0].timestamp)
  const lastTime = Date.parse(values[values.length - 1].timestamp)
  const timeSpan = lastTime - firstTime || 1
  const path = values.map((point, index) => {
    const x = margin.left + ((Date.parse(point.timestamp) - firstTime) / timeSpan) * plotWidth
    const y = margin.top + ((maxValue + span * 0.05 - point.value) / (span * 1.1)) * plotHeight
    return `${index === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
  }).join(' ')

  return (
    <article className="live-chart-card">
      <h4>{title}</h4>
      <div className="live-chart-plot">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title} over time`}>
          {[0, 0.5, 1].map((fraction) => {
            const y = margin.top + fraction * plotHeight
            const value = maxValue + span * 0.05 - fraction * span * 1.1
            return (
              <g key={fraction}>
                <line className="live-chart-grid-line" x1={margin.left} x2={width - margin.right} y1={y} y2={y} />
                <text className="live-chart-label" x={margin.left - 7} y={y + 3} textAnchor="end">
                  {value.toFixed(1)}
                </text>
              </g>
            )
          })}
          <path className="live-chart-line" d={path} />
          {values.map((point) => {
            const x = margin.left + ((Date.parse(point.timestamp) - firstTime) / timeSpan) * plotWidth
            const y = margin.top + ((maxValue + span * 0.05 - point.value) / (span * 1.1)) * plotHeight
            return (
              <circle key={`${point.timestamp}-${point.value}`} className="live-chart-point" cx={x} cy={y} r="3">
                <title>{new Date(point.timestamp).toLocaleString()}: {point.value.toFixed(2)} {unit}</title>
              </circle>
            )
          })}
          <text className="live-chart-label" x={margin.left} y={height - 10}>
            {new Date(firstTime).toLocaleTimeString()}
          </text>
          <text className="live-chart-label" x={width - margin.right} y={height - 10} textAnchor="end">
            {new Date(lastTime).toLocaleTimeString()}
          </text>
        </svg>
      </div>
      <p className="live-chart-unit">{unit} · {values.length} points</p>
    </article>
  )
}

export default function LiveMonitoring() {
  const [machines, setMachines] = useState<Machine[]>([])
  const [selectedMachineId, setSelectedMachineId] = useState(MACHINE_IDS[0])
  const [liveReadings, setLiveReadings] = useState<Record<string, Telemetry>>({})
  const [livePredictions, setLivePredictions] = useState<Record<string, Prediction>>({})
  const [alerts, setAlerts] = useState<MachineAlert[]>([])
  const [alertConfig, setAlertConfig] = useState<AlertConfiguration | null>(null)
  const [alertThresholds, setAlertThresholds] = useState({
    failureProbability: '0.75',
    temperatureMax: '',
    vibrationMax: '',
  })
  const [sensorSummaries, setSensorSummaries] = useState<SensorSummary[]>([])
  const [predictionHistory, setPredictionHistory] = useState<Prediction[]>([])
  const [capabilities, setCapabilities] = useState<PredictionCapabilities | null>(null)
  const [scheduler, setScheduler] = useState<SchedulerStatus | null>(null)
  const [storage, setStorage] = useState<StorageStatus | null>(null)
  const [socketStatus, setSocketStatus] = useState('connecting')
  const [selectedRangeMinutes, setSelectedRangeMinutes] = useState(60)
  const [predictionIntervalInput, setPredictionIntervalInput] = useState('5')
  const [sensorIntervalInput, setSensorIntervalInput] = useState('5')
  const [scenarioInputs, setScenarioInputs] = useState<Record<string, string>>({})
  const [actionBusy, setActionBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [now, setNow] = useState(0)

  const refreshStatus = useCallback(async () => {
    const [simulatorStatus, capabilityStatus, schedulerStatus, storageStatus, alertList] = await Promise.all([
      fetchJson<SimulatorStatus>('/api/simulator/status'),
      fetchJson<PredictionCapabilities>('/api/streaming/prediction-capabilities'),
      fetchJson<SchedulerStatus>('/api/streaming/prediction-scheduler'),
      fetchJson<StorageStatus>('/api/storage/status'),
      fetchJson<MachineAlert[]>('/api/alerts?limit=100'),
    ])
    setMachines(simulatorStatus.machines)
    setSensorIntervalInput(String(simulatorStatus.interval_seconds))
    setCapabilities(capabilityStatus)
    setScheduler(schedulerStatus)
    setPredictionIntervalInput(String(schedulerStatus.interval_seconds))
    setStorage(storageStatus)
    setAlerts(alertList)
  }, [])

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
            setLiveReadings((previous) => ({ ...previous, [reading.machine_id]: reading }))
            setMachines((previous) => previous.map((machine) => (
              machine.machine_id === reading.machine_id
                ? { ...machine, latest_reading: reading }
                : machine
            )))
          } else if (parsed.type === 'prediction') {
            const prediction = parsed.data as Prediction
            setLivePredictions((previous) => ({ ...previous, [prediction.machine_id]: prediction }))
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
  }, [])

  useEffect(() => {
    let active = true
    let inFlight = false
    const refreshMachineHistory = async () => {
      if (inFlight) return
      inFlight = true
      const query = `machine_id=${encodeURIComponent(selectedMachineId)}&limit=1440`
      try {
        const [summaries, history, sensorHistory] = await Promise.all([
          fetchJson<SensorSummary[]>(`/api/streaming/sensor-summaries?${query}`),
          fetchJson<Prediction[]>(`/api/streaming/prediction-history?machine_id=${encodeURIComponent(selectedMachineId)}&limit=1000`),
          fetchJson<{ readings: Telemetry[] }>(`/api/sensors/history/${encodeURIComponent(selectedMachineId)}`),
        ])
        if (!active) return
        setSensorSummaries(summaries)
        setPredictionHistory(history)
        const latestHistoricalPrediction = history.at(-1)
        if (latestHistoricalPrediction) {
          setLivePredictions((previous) => ({
            ...previous,
            [selectedMachineId]: latestHistoricalPrediction,
          }))
        }
        const latest = sensorHistory.readings.at(-1)
        if (latest) setLiveReadings((previous) => ({ ...previous, [selectedMachineId]: latest }))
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
  }, [selectedMachineId])

  const selectedMachine = machines.find((machine) => machine.machine_id === selectedMachineId)
  const scenarioInput = scenarioInputs[selectedMachineId] ?? selectedMachine?.scenario ?? 'normal'
  const latestReading = liveReadings[selectedMachineId] ?? selectedMachine?.latest_reading ?? null
  const latestPrediction = livePredictions[selectedMachineId] ?? null
  const cutoff = now - selectedRangeMinutes * 60 * 1000
  const visibleSummaries = useMemo(
    () => filterByTimeRange(sensorSummaries, (summary) => summary.interval_end, cutoff),
    [sensorSummaries, cutoff],
  )
  const visiblePredictions = useMemo(
    () => filterByTimeRange(predictionHistory, (item) => item.prediction_timestamp, cutoff),
    [predictionHistory, cutoff],
  )

  const getSensorPoints = (field: keyof SensorValues): TimePoint[] => {
    const points = visibleSummaries.map((summary) => ({
      timestamp: summary.interval_end,
      value: summary.sensors[field]?.average ?? null,
    }))
    if (latestReading && Date.parse(latestReading.timestamp) >= cutoff) {
      points.push({
        timestamp: latestReading.timestamp,
        value: latestReading.sensor_values[field],
      })
    }
    return sortTimePoints(points)
  }

  const getPredictionPoints = (selector: (item: Prediction) => number | null): TimePoint[] => {
    const points = visiblePredictions.map((item) => ({
      timestamp: item.prediction_timestamp,
      value: selector(item),
    }))
    if (latestPrediction && Date.parse(latestPrediction.prediction_timestamp) >= cutoff) {
      points.push({
        timestamp: latestPrediction.prediction_timestamp,
        value: selector(latestPrediction),
      })
    }
    return sortTimePoints(points)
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

  const simulatorAction = (action: 'start' | 'stop' | 'pause' | 'resume') => runAction(async () => {
    await fetchJson(`/api/simulator/${action}?machine_id=${encodeURIComponent(selectedMachineId)}`, {
      method: 'POST',
    })
  }, `Simulator ${action} request completed for ${selectedMachineId}.`)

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
    return now - Date.parse(reading.timestamp) > 30000 ? 'Stale' : machine.state
  }

  return (
    <section className="live-monitoring-section" aria-labelledby="live-monitoring-title">
      <div className="live-monitoring-heading">
        <div>
          <p className="eyebrow">Continuous monitoring</p>
          <h2 id="live-monitoring-title">Live Machine Monitoring</h2>
          <p>Sensor ingestion and advisory predictions run independently. Unsupported model outputs are shown as unavailable.</p>
        </div>
        <div className={`live-connection ${socketStatus}`} role="status">
          <span aria-hidden="true" />
          Dashboard stream: {socketStatus}
        </div>
      </div>

      {error && <p className="live-message error" role="alert">{error}</p>}
      {notice && <p className="live-message success" role="status">{notice}</p>}

      <div className="live-machine-overview" aria-label="Registered machines">
        {MACHINE_IDS.map((machineId) => {
          const machine = machines.find((item) => item.machine_id === machineId)
          const reading = liveReadings[machineId] ?? machine?.latest_reading ?? null
          const state = stateLabel(machine)
          return (
            <button
              type="button"
              key={machineId}
              className={`live-machine-card${selectedMachineId === machineId ? ' selected' : ''}`}
              onClick={() => setSelectedMachineId(machineId)}
              aria-pressed={selectedMachineId === machineId}
            >
              <span className="live-machine-card-top">
                <strong>{machine?.name ?? machineId}</strong>
                <span className={`live-state ${state.toLowerCase().replaceAll(' ', '-')}`}>{state}</span>
              </span>
              <span>{machineId} · {machine?.equipment_type ?? 'Equipment'} · {machine?.location ?? 'Location unavailable'}</span>
              <span>AI4I type {machine?.machine_type ?? '—'} · {machine?.scenario ?? 'normal'}</span>
              <small>
                {reading
                  ? `Last reading ${new Date(reading.timestamp).toLocaleTimeString()} · ${reading.data_source}`
                  : 'No sensor reading received yet'}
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
              <p className="panel-subtitle">Controls affect the local simulator only.</p>
            </div>
            <label>
              Machine
              <select value={selectedMachineId} onChange={(event) => setSelectedMachineId(event.target.value)}>
                {MACHINE_IDS.map((machineId) => <option key={machineId} value={machineId}>{machineId}</option>)}
              </select>
            </label>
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
              ['Anomaly detection', capabilities?.anomaly_detection],
              ['Sensor forecasting', capabilities?.forecasting],
              ['Remaining useful life', capabilities?.rul],
            ] as const).map(([label, capability]) => (
              <li key={label}>
                <span>{label}</span>
                <strong className={capability?.available ? 'available' : 'unavailable'}>
                  {capability?.status ?? 'checking'}
                </strong>
                <small>{capability?.reason ?? 'Checking model compatibility.'}</small>
              </li>
            ))}
          </ul>
          <p className="model-safety-note">
            Predictions are advisory. A simulated anomaly is not a confirmed machine failure.
          </p>
        </div>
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

      <div className="live-readings-panel panel">
        <div className="panel-header">
          <div>
            <h3>{selectedMachineId} sensor readings</h3>
            <p className="panel-subtitle">
              {latestReading
                ? `${latestReading.operating_status} · ${latestReading.data_source} · ${new Date(latestReading.timestamp).toLocaleString()}`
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
                {latestReading ? latestReading.sensor_values[field].toFixed(2) : '—'}
                <small>{latestReading ? ` ${unit}` : ''}</small>
              </strong>
            </div>
          ))}
        </div>
      </div>

      <div className="live-chart-toolbar">
        <h3>Machine history</h3>
        <a className="secondary-button live-export-link" href={apiUrl('/api/streaming/predictions/export.csv')}>
          Export prediction history
        </a>
      </div>
      <div className="live-chart-grid">
        <TimeSeriesChart
          title="Failure probability"
          unit="probability"
          points={getPredictionPoints((item) => item.failure_prediction.probability)}
          emptyMessage={capabilities?.failure_prediction.available
            ? 'No completed prediction history for this range.'
            : 'No compatible failure model is available; no probability is generated.'}
        />
        <TimeSeriesChart title="Temperature" unit="°C" points={getSensorPoints('temperature_c')} emptyMessage="No temperature readings in this range." />
        <TimeSeriesChart title="Vibration" unit="mm/s" points={getSensorPoints('vibration_mm_s')} emptyMessage="No vibration readings in this range." />
        <TimeSeriesChart title="Pressure" unit="bar" points={getSensorPoints('pressure_bar')} emptyMessage="No pressure readings in this range." />
        <TimeSeriesChart title="Rotational speed" unit="rpm" points={getSensorPoints('rotational_speed_rpm')} emptyMessage="No speed readings in this range." />
        <TimeSeriesChart title="Torque" unit="Nm" points={getSensorPoints('torque_nm')} emptyMessage="No torque readings in this range." />
        <TimeSeriesChart title="Electrical current" unit="A" points={getSensorPoints('current_a')} emptyMessage="No current readings in this range." />
        <TimeSeriesChart
          title="Anomaly score"
          unit="score"
          points={getPredictionPoints((item) => item.anomaly_detection.score)}
          emptyMessage={capabilities?.anomaly_detection.available
            ? 'No anomaly history is available.'
            : 'No compatible streaming anomaly model is available.'}
        />
        <TimeSeriesChart
          title="Remaining useful life"
          unit={latestPrediction?.rul.unit ?? 'unit'}
          points={getPredictionPoints((item) => item.rul.estimate)}
          emptyMessage={capabilities?.rul.available
            ? 'No validated RUL history is available.'
            : 'RUL is unsupported without compatible run-to-failure data and asset history.'}
        />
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
              <p>
                Failure probability:{' '}
                <strong>
                  {latestPrediction.failure_prediction.probability === null
                    ? 'Unavailable'
                    : `${(latestPrediction.failure_prediction.probability * 100).toFixed(1)}%`}
                </strong>
              </p>
              {latestPrediction.failure_prediction.reason && (
                <p className="live-chart-empty">{latestPrediction.failure_prediction.reason}</p>
              )}
              <small>Evaluated {new Date(latestPrediction.prediction_timestamp).toLocaleString()}</small>
            </>
          ) : (
            <p className="live-chart-empty">Waiting for the next eligible sensor reading.</p>
          )}
        </section>

        <section className="panel live-storage-panel" aria-labelledby="live-storage-heading">
          <div className="panel-header">
            <div>
              <h3 id="live-storage-heading">Storage health</h3>
              <p className="panel-subtitle">Raw readings are held temporarily; prediction history and minute summaries are retained.</p>
            </div>
          </div>
          <div className="live-storage-grid">
            <span>Database<strong>{formatBytes(storage?.database_size_bytes ?? NaN)}</strong></span>
            <span>Raw buffer<strong>{formatBytes(storage?.raw_buffer_size_bytes ?? NaN)}</strong></span>
            <span>Aggregates<strong>{formatBytes(storage?.aggregated_sensor_size_bytes ?? NaN)}</strong></span>
            <span>Prediction history<strong>{formatBytes(storage?.prediction_history_size_bytes ?? NaN)}</strong></span>
            <span>Diagnostic data<strong>{formatBytes(storage?.diagnostic_data_size_bytes ?? NaN)}</strong></span>
            <span>Available disk<strong>{formatBytes(storage?.available_disk_bytes ?? NaN)}</strong></span>
            <span>Saved predictions<strong>{storage?.prediction_history_records ?? '—'}</strong></span>
          </div>
          {storage?.disk_space_warning && (
            <p className="live-message error" role="alert">Available disk space is below the configured warning threshold.</p>
          )}
          <button type="button" className="secondary-button" disabled={actionBusy} onClick={() => void createBackup()}>
            Create database backup
          </button>
        </section>
      </div>
    </section>
  )
}
