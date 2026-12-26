import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, renameSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'

const temporaryDirectory = mkdtempSync(join(tmpdir(), 'iron-pulse-live-utils-'))
let utilities
try {
  const compilerPath = fileURLToPath(new URL('../node_modules/typescript/bin/tsc', import.meta.url))
  const sourcePath = fileURLToPath(new URL('./liveMonitoringUtils.ts', import.meta.url))
  execFileSync(process.execPath, [
    compilerPath,
    '--ignoreConfig',
    '--target', 'ES2022',
    '--module', 'ES2022',
    '--moduleResolution', 'Bundler',
    '--skipLibCheck',
    '--outDir', temporaryDirectory,
    sourcePath,
  ])
  const compiledPath = join(temporaryDirectory, 'liveMonitoringUtils.js')
  const modulePath = join(temporaryDirectory, 'liveMonitoringUtils.mjs')
  renameSync(compiledPath, modulePath)
  utilities = await import(pathToFileURL(modulePath).href)
} finally {
  rmSync(temporaryDirectory, { recursive: true, force: true })
}

test('filters historical data inside the selected time window and ignores invalid timestamps', () => {
  const records = [
    { timestamp: '2026-12-22T18:00:00Z', value: 1 },
    { timestamp: 'not-a-date', value: 2 },
    { timestamp: '2026-12-22T18:01:00Z', value: 3 },
    { timestamp: '2026-12-22T18:02:00Z', value: 4 },
  ]

  assert.deepEqual(
    utilities.filterByTimeRange(
      records,
      (record) => record.timestamp,
      Date.parse('2026-12-22T18:01:00Z'),
      Date.parse('2026-12-22T18:01:00Z'),
    ),
    [{ timestamp: '2026-12-22T18:01:00Z', value: 3 }],
  )
})

test('adds future chart padding after the latest forecast point', () => {
  const rangeStart = Date.parse('2026-12-22T18:00:00Z')
  const rangeEnd = Date.parse('2026-12-22T19:00:00Z')
  const points = [
    { timestamp: '2026-12-22T18:50:00Z', value: 10 },
    { timestamp: '2026-12-22T19:05:00Z', value: 12 },
    { timestamp: 'invalid', value: 11 },
  ]

  assert.deepEqual(
    utilities.getTimeSeriesDomain(points, rangeStart, rangeEnd),
    { start: rangeStart, end: Date.parse('2026-12-22T19:05:00Z') },
  )
  assert.deepEqual(
    utilities.getTimeSeriesDomain(points.slice(0, 1), rangeStart, rangeEnd),
    { start: rangeStart, end: rangeEnd },
  )
  assert.deepEqual(
    utilities.getTimeSeriesDomain(points.slice(0, 1), rangeStart, rangeEnd, 20 * 60 * 1000),
    { start: rangeStart, end: rangeEnd + 20 * 60 * 1000 },
  )
  assert.deepEqual(
    utilities.getTimeSeriesDomain(points, rangeStart, rangeEnd, 20 * 60 * 1000),
    { start: rangeStart, end: Date.parse('2026-12-22T19:25:00Z') },
  )
})

test('filters forecast points to the 20-minute future window', () => {
  const rangeEnd = Date.parse('2026-12-22T19:10:00Z')
  const points = [
    { timestamp: '2026-12-22T19:09:30Z', value: 10 },
    { timestamp: '2026-12-22T19:29:30Z', value: 11 },
    { timestamp: '2026-12-22T19:31:00Z', value: 12 },
  ]

  assert.deepEqual(
    utilities.filterForecastPointsForChart(
      points,
      rangeEnd,
      20 * 60 * 1000,
    ),
    points.slice(0, 2),
  )
})

test('detects when a chart time range crosses the local calendar date', () => {
  const beforeMidnight = new Date(2026, 11, 25, 23, 58).getTime()
  const afterMidnight = new Date(2026, 11, 26, 0, 58).getTime()
  const sameDay = new Date(2026, 11, 25, 23, 59).getTime()

  assert.equal(utilities.timeRangeCrossesLocalDate(beforeMidnight, afterMidnight), true)
  assert.equal(utilities.timeRangeCrossesLocalDate(beforeMidnight, sameDay), false)
})

test('sorts graph points chronologically without mutating the caller array', () => {
  const points = [
    { timestamp: '2026-12-22T18:02:00Z', value: 2 },
    { timestamp: '2026-12-22T18:01:00Z', value: 1 },
  ]

  assert.deepEqual(utilities.sortTimePoints(points).map((point) => point.value), [1, 2])
  assert.equal(points[0].value, 2)
})

test('deduplicates live/history records by key and prefers the latest record', () => {
  const history = [
    { id: 'machine:1', value: 'stored' },
    { id: 'machine:2', value: 'other' },
  ]
  const live = { id: 'machine:1', value: 'live' }

  assert.deepEqual(
    utilities.deduplicateByKey([...history, live], (record) => record.id),
    [live, history[1]],
  )
})

test('breaks time-series segments at missing values and long data gaps', () => {
  const start = Date.parse('2026-12-22T18:00:00Z')
  const points = [
    { timestamp: new Date(start).toISOString(), value: 1 },
    { timestamp: new Date(start + 60_000).toISOString(), value: 2 },
    { timestamp: new Date(start + 90_000).toISOString(), value: null },
    { timestamp: new Date(start + 120_000).toISOString(), value: 3 },
    { timestamp: new Date(start + 600_000).toISOString(), value: 4 },
  ]

  assert.deepEqual(
    utilities.splitTimePointsIntoSegments(points, 180_000).map((segment) => (
      segment.map((point) => point.value)
    )),
    [[1, 2], [3], [4]],
  )
})

test('formats probabilities as percentages while preserving other chart units', () => {
  assert.equal(utilities.formatTimeSeriesValue(0.236, 'probability'), '23.6%')
  assert.equal(utilities.formatTimeSeriesValue(74.2, 'health'), '74.2%')
  assert.equal(utilities.formatTimeSeriesValue(56.789, '°C'), '56.79 °C')
})

test('converts RUL estimates to hours and rejects cycles without a valid sample interval', () => {
  assert.equal(utilities.convertRulEstimateToHours(720, 'cycles', 5), 1)
  assert.equal(utilities.convertRulEstimateToHours(2, 'hours'), 2)
  assert.equal(utilities.convertRulEstimateToHours(120, 'minutes'), 2)
  assert.equal(utilities.convertRulEstimateToHours(720, 'cycles'), null)
  assert.equal(utilities.convertRulEstimateToHours(720, 'cycles', 0), null)
  assert.equal(utilities.convertRulEstimateToHours(-1, 'hours'), null)
})

test('retains the newest completed forecast when later predictions are incomplete or older', () => {
  const firstForecast = {
    predictionTimestamp: '2026-12-22T18:00:00Z',
    method: 'linear trend',
    forecasts: {
      temperature_c: { status: 'completed', forecast: [{ timestamp: '2026-12-22T18:01:00Z', value: 71 }] },
    },
  }
  const initial = utilities.mergeCompletedForecastSnapshots({}, [firstForecast])
  const merged = utilities.mergeCompletedForecastSnapshots(initial, [
    {
      predictionTimestamp: '2026-12-22T18:02:00Z',
      forecasts: {
        temperature_c: { status: 'warming_up', forecast: [] },
        vibration_mm_s: { status: 'completed', forecast: [{ timestamp: '2026-12-22T18:03:00Z', value: 4 }] },
      },
    },
    {
      predictionTimestamp: '2026-12-22T17:59:00Z',
      forecasts: {
        temperature_c: { status: 'completed', forecast: [{ timestamp: '2026-12-22T18:00:00Z', value: 65 }] },
      },
    },
  ])

  assert.equal(merged.temperature_c.forecast.forecast[0].value, 71)
  assert.equal(merged.temperature_c.predictionTimestamp, firstForecast.predictionTimestamp)
  assert.equal(merged.vibration_mm_s.forecast.forecast[0].value, 4)
  assert.deepEqual(Object.keys(initial), ['temperature_c'])
})

test('formats storage sizes and rejects invalid values', () => {
  assert.equal(utilities.formatBytes(0), '0 B')
  assert.equal(utilities.formatBytes(1536), '1.5 KB')
  assert.equal(utilities.formatBytes(Number.NaN), 'Unavailable')
})

test('formats machine runtime with days and rejects invalid durations', () => {
  assert.equal(utilities.formatRuntime(0), '00:00:00')
  assert.equal(utilities.formatRuntime(3661), '01:01:01')
  assert.equal(utilities.formatRuntime(90061), '1d 01:01:01')
  assert.equal(utilities.formatRuntime(-1), 'Unavailable')
})

test('determines reading freshness from local receipt time', () => {
  assert.equal(utilities.isReadingStale(undefined, 1000), true)
  assert.equal(utilities.isReadingStale(Number.NaN, 1000), true)
  assert.equal(utilities.isReadingStale(1000, 31_000), false)
  assert.equal(utilities.isReadingStale(1000, 31_001), true)
})

test('assesses motor values against non-overlapping illustrative limit boundaries', () => {
  const profile = utilities.assessMachineOperatingLimits('Electric Motor', {
    temperature_c: 70,
    vibration_mm_s: 4.5,
    rotational_speed_rpm: 1300,
    current_a: 60,
  })

  assert.equal(profile.exampleCapacityKw, 30)
  assert.equal(profile.measurements.find((item) => item.name === 'Temperature').status, 'normal')
  assert.equal(profile.measurements.find((item) => item.name === 'Vibration').status, 'manageable')
  assert.equal(profile.measurements.find((item) => item.name === 'Speed').status, 'manageable')
  assert.equal(profile.measurements.find((item) => item.name === 'Current').status, 'manageable')
  assert.equal(profile.measurements.find((item) => item.name === 'Voltage').status, 'not_measured')

  const highRisk = utilities.assessMachineOperatingLimits('Motor', {
    temperature_c: 85.1,
    vibration_mm_s: 4.51,
    rotational_speed_rpm: 1551,
    current_a: 60.1,
  })
  assert.equal(highRisk.measurements.find((item) => item.name === 'Temperature').status, 'highly_risky')
  assert.equal(highRisk.measurements.find((item) => item.name === 'Vibration').status, 'highly_risky')
  assert.equal(highRisk.measurements.find((item) => item.name === 'Speed').status, 'highly_risky')
  assert.equal(highRisk.measurements.find((item) => item.name === 'Current').status, 'highly_risky')
})

test('assesses compressor pressure boundaries and does not map pump pressure to pump head', () => {
  const compressor = utilities.assessMachineOperatingLimits('Air Compressor', {
    pressure_bar: 9,
  })
  const pump = utilities.assessMachineOperatingLimits('Industrial Water Pump', {
    pressure_bar: 8,
    temperature_c: 29,
  })

  assert.equal(compressor.exampleCapacityKw, 55)
  assert.equal(compressor.measurements.find((item) => item.name === 'Pressure').status, 'manageable')
  const compressorHighPressure = utilities.assessMachineOperatingLimits('Compressor', { pressure_bar: 9.01 })
  assert.equal(compressorHighPressure.measurements.find((item) => item.name === 'Pressure').status, 'highly_risky')
  assert.equal(pump.exampleCapacityKw, 22)
  assert.equal(pump.measurements.find((item) => item.name === 'Pump head').status, 'not_measured')
  assert.equal(pump.measurements.find((item) => item.name === 'Temperature').status, 'outside_reference')
  assert.equal(utilities.assessMachineOperatingLimits('Unknown equipment', {}), null)
})
