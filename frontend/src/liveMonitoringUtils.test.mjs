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

test('filters historical data at the selected time boundary and ignores invalid timestamps', () => {
  const records = [
    { timestamp: '2026-12-22T18:00:00Z', value: 1 },
    { timestamp: 'not-a-date', value: 2 },
    { timestamp: '2026-12-22T18:01:00Z', value: 3 },
  ]

  assert.deepEqual(
    utilities.filterByTimeRange(
      records,
      (record) => record.timestamp,
      Date.parse('2026-12-22T18:01:00Z'),
    ),
    [{ timestamp: '2026-12-22T18:01:00Z', value: 3 }],
  )
})

test('sorts graph points chronologically without mutating the caller array', () => {
  const points = [
    { timestamp: '2026-12-22T18:02:00Z', value: 2 },
    { timestamp: '2026-12-22T18:01:00Z', value: 1 },
  ]

  assert.deepEqual(utilities.sortTimePoints(points).map((point) => point.value), [1, 2])
  assert.equal(points[0].value, 2)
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
