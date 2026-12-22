export type TimePoint = {
  timestamp: string
  value: number | null
}

export function filterByTimeRange<T>(
  records: T[],
  getTimestamp: (record: T) => string,
  cutoffMilliseconds: number,
): T[] {
  return records.filter((record) => {
    const timestamp = Date.parse(getTimestamp(record))
    return Number.isFinite(timestamp) && timestamp >= cutoffMilliseconds
  })
}

export function sortTimePoints(points: TimePoint[]): TimePoint[] {
  return [...points].sort(
    (left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp),
  )
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return 'Unavailable'
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unitIndex = 0
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  return `${value.toFixed(1)} ${units[unitIndex]}`
}
