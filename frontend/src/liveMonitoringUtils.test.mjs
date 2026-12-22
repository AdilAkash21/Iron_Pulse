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
