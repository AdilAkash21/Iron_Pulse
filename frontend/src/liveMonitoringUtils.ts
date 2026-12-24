export type TimePoint = {
  timestamp: string
  value: number | null
}

export type LimitSensorValues = Partial<Record<
  | 'temperature_c'
  | 'vibration_mm_s'
  | 'pressure_bar'
  | 'rotational_speed_rpm'
  | 'current_a'
  | 'voltage_v'
  | 'air_delivery_m3_min'
  | 'flow_rate_m3_h'
  | 'pump_head_m',
  number | null
>>

type NumericRange = {
  minimum?: number
  maximum?: number
  includeMinimum?: boolean
  includeMaximum?: boolean
}

type LimitBand = {
  label: string
  ranges: NumericRange[]
}

type MachineLimitMeasurement = {
  name: string
  sensor: keyof LimitSensorValues | null
  unit: string
  normal: LimitBand
  manageable: LimitBand
  highlyRisky: LimitBand
}

type MachineLimitProfile = {
  equipmentType: string
  exampleCapacityKw: number
  ratedSpecification: string
  measurements: MachineLimitMeasurement[]
}

export type MachineLimitAssessment = Omit<MachineLimitProfile, 'measurements'> & {
  measurements: Array<MachineLimitMeasurement & {
    value: number | null
    status: 'normal' | 'manageable' | 'highly_risky' | 'outside_reference' | 'not_measured'
  }>
}

const VIBRATION_LIMIT: MachineLimitMeasurement = {
  name: 'Vibration',
  sensor: 'vibration_mm_s',
  unit: 'mm/s',
  normal: { label: '0–2.8', ranges: [{ minimum: 0, maximum: 2.8 }] },
  manageable: { label: '>2.8–4.5', ranges: [{ minimum: 2.8, maximum: 4.5, includeMinimum: false }] },
  highlyRisky: { label: '>4.5', ranges: [{ minimum: 4.5, includeMinimum: false }] },
}

const MACHINE_LIMIT_PROFILES: Record<string, MachineLimitProfile> = {
  motor: {
    equipmentType: 'Electric motor',
    exampleCapacityKw: 30,
    ratedSpecification: 'Rated speed 1,450 RPM',
    measurements: [
      {
        name: 'Temperature',
        sensor: 'temperature_c',
        unit: '°C',
        normal: { label: '40–70', ranges: [{ minimum: 40, maximum: 70 }] },
        manageable: { label: '>70–85', ranges: [{ minimum: 70, maximum: 85, includeMinimum: false }] },
        highlyRisky: { label: '>85', ranges: [{ minimum: 85, includeMinimum: false }] },
      },
      VIBRATION_LIMIT,
      {
        name: 'Speed',
        sensor: 'rotational_speed_rpm',
        unit: 'RPM',
        normal: { label: '1,400–1,500', ranges: [{ minimum: 1400, maximum: 1500 }] },
        manageable: {
          label: '1,300–<1,400 / >1,500–1,550',
          ranges: [
            { minimum: 1300, maximum: 1400, includeMaximum: false },
            { minimum: 1500, maximum: 1550, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<1,300 / >1,550',
          ranges: [
            { maximum: 1300, includeMaximum: false },
            { minimum: 1550, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Current',
        sensor: 'current_a',
        unit: 'A',
        normal: { label: '0–50', ranges: [{ minimum: 0, maximum: 50 }] },
        manageable: { label: '>50–60', ranges: [{ minimum: 50, maximum: 60, includeMinimum: false }] },
        highlyRisky: { label: '>60', ranges: [{ minimum: 60, includeMinimum: false }] },
      },
      {
        name: 'Voltage',
        sensor: 'voltage_v',
        unit: 'V',
        normal: { label: '380–420', ranges: [{ minimum: 380, maximum: 420 }] },
        manageable: {
          label: '360–<380 / >420–440',
          ranges: [
            { minimum: 360, maximum: 380, includeMaximum: false },
            { minimum: 420, maximum: 440, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<360 / >440',
          ranges: [
            { maximum: 360, includeMaximum: false },
            { minimum: 440, includeMinimum: false },
          ],
        },
      },
    ],
  },
  compressor: {
    equipmentType: 'Air compressor',
    exampleCapacityKw: 55,
    ratedSpecification: 'Rated pressure 8 bar',
    measurements: [
      {
        name: 'Temperature',
        sensor: 'temperature_c',
        unit: '°C',
        normal: { label: '60–85', ranges: [{ minimum: 60, maximum: 85 }] },
        manageable: { label: '>85–95', ranges: [{ minimum: 85, maximum: 95, includeMinimum: false }] },
        highlyRisky: { label: '>95', ranges: [{ minimum: 95, includeMinimum: false }] },
      },
      VIBRATION_LIMIT,
      {
        name: 'Pressure',
        sensor: 'pressure_bar',
        unit: 'bar',
        normal: { label: '7.5–8.5', ranges: [{ minimum: 7.5, maximum: 8.5 }] },
        manageable: {
          label: '7–<7.5 / >8.5–9',
          ranges: [
            { minimum: 7, maximum: 7.5, includeMaximum: false },
            { minimum: 8.5, maximum: 9, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<7 / >9',
          ranges: [
            { maximum: 7, includeMaximum: false },
            { minimum: 9, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Speed',
        sensor: 'rotational_speed_rpm',
        unit: 'RPM',
        normal: { label: '1,400–1,500', ranges: [{ minimum: 1400, maximum: 1500 }] },
        manageable: {
          label: '1,300–<1,400 / >1,500–1,600',
          ranges: [
            { minimum: 1300, maximum: 1400, includeMaximum: false },
            { minimum: 1500, maximum: 1600, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<1,300 / >1,600',
          ranges: [
            { maximum: 1300, includeMaximum: false },
            { minimum: 1600, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Current',
        sensor: 'current_a',
        unit: 'A',
        normal: { label: '0–100', ranges: [{ minimum: 0, maximum: 100 }] },
        manageable: { label: '>100–110', ranges: [{ minimum: 100, maximum: 110, includeMinimum: false }] },
        highlyRisky: { label: '>110', ranges: [{ minimum: 110, includeMinimum: false }] },
      },
      {
        name: 'Air delivery',
        sensor: 'air_delivery_m3_min',
        unit: 'm³/min',
        normal: { label: '8–11', ranges: [{ minimum: 8, maximum: 11 }] },
        manageable: {
          label: '6–<8 / >11–12',
          ranges: [
            { minimum: 6, maximum: 8, includeMaximum: false },
            { minimum: 11, maximum: 12, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<6 / >12',
          ranges: [
            { maximum: 6, includeMaximum: false },
            { minimum: 12, includeMinimum: false },
          ],
        },
      },
    ],
  },
  pump: {
    equipmentType: 'Industrial water pump',
    exampleCapacityKw: 22,
    ratedSpecification: 'Rated flow rate 100 m³/h',
    measurements: [
      {
        name: 'Temperature',
        sensor: 'temperature_c',
        unit: '°C',
        normal: { label: '30–65', ranges: [{ minimum: 30, maximum: 65 }] },
        manageable: { label: '>65–80', ranges: [{ minimum: 65, maximum: 80, includeMinimum: false }] },
        highlyRisky: { label: '>80', ranges: [{ minimum: 80, includeMinimum: false }] },
      },
      VIBRATION_LIMIT,
      {
        name: 'Flow rate',
        sensor: 'flow_rate_m3_h',
        unit: 'm³/h',
        normal: { label: '90–110', ranges: [{ minimum: 90, maximum: 110 }] },
        manageable: {
          label: '70–<90 / >110–120',
          ranges: [
            { minimum: 70, maximum: 90, includeMaximum: false },
            { minimum: 110, maximum: 120, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<70 / >120',
          ranges: [
            { maximum: 70, includeMaximum: false },
            { minimum: 120, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Pump head',
        sensor: 'pump_head_m',
        unit: 'm',
        normal: { label: '35–45', ranges: [{ minimum: 35, maximum: 45 }] },
        manageable: {
          label: '30–<35 / >45–50',
          ranges: [
            { minimum: 30, maximum: 35, includeMaximum: false },
            { minimum: 45, maximum: 50, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<30 / >50',
          ranges: [
            { maximum: 30, includeMaximum: false },
            { minimum: 50, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Speed',
        sensor: 'rotational_speed_rpm',
        unit: 'RPM',
        normal: { label: '1,400–1,500', ranges: [{ minimum: 1400, maximum: 1500 }] },
        manageable: {
          label: '1,300–<1,400 / >1,500–1,550',
          ranges: [
            { minimum: 1300, maximum: 1400, includeMaximum: false },
            { minimum: 1500, maximum: 1550, includeMinimum: false },
          ],
        },
        highlyRisky: {
          label: '<1,300 / >1,550',
          ranges: [
            { maximum: 1300, includeMaximum: false },
            { minimum: 1550, includeMinimum: false },
          ],
        },
      },
      {
        name: 'Current',
        sensor: 'current_a',
        unit: 'A',
        normal: { label: '0–40', ranges: [{ minimum: 0, maximum: 40 }] },
        manageable: { label: '>40–45', ranges: [{ minimum: 40, maximum: 45, includeMinimum: false }] },
        highlyRisky: { label: '>45', ranges: [{ minimum: 45, includeMinimum: false }] },
      },
    ],
  },
}

function contains(range: NumericRange, value: number): boolean {
  const aboveMinimum = range.minimum === undefined
    || (range.includeMinimum === false ? value > range.minimum : value >= range.minimum)
  const belowMaximum = range.maximum === undefined
    || (range.includeMaximum === false ? value < range.maximum : value <= range.maximum)
  return aboveMinimum && belowMaximum
}

function statusFor(measurement: MachineLimitMeasurement, value: number) {
  if (measurement.highlyRisky.ranges.some((range) => contains(range, value))) return 'highly_risky'
  if (measurement.manageable.ranges.some((range) => contains(range, value))) return 'manageable'
  if (measurement.normal.ranges.some((range) => contains(range, value))) return 'normal'
  return 'outside_reference'
}

export function assessMachineOperatingLimits(
  equipmentType: string | null | undefined,
  values: LimitSensorValues | null | undefined,
): MachineLimitAssessment | null {
  const normalizedType = equipmentType?.toLowerCase().replace(/[^a-z]/g, '') ?? ''
  const profileKey = normalizedType.includes('compressor')
    ? 'compressor'
    : normalizedType.includes('pump')
      ? 'pump'
      : normalizedType.includes('motor')
        ? 'motor'
        : null
  if (!profileKey) return null

  const profile = MACHINE_LIMIT_PROFILES[profileKey]
  return {
    ...profile,
    measurements: profile.measurements.map((measurement) => {
      const candidate = measurement.sensor ? values?.[measurement.sensor] : undefined
      const value = typeof candidate === 'number' && Number.isFinite(candidate) ? candidate : null
      return {
        ...measurement,
        value,
        status: value === null ? 'not_measured' : statusFor(measurement, value),
      }
    }),
  }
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

export function formatRuntime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Unavailable'
  const totalSeconds = Math.floor(seconds)
  const days = Math.floor(totalSeconds / 86400)
  const hours = Math.floor((totalSeconds % 86400) / 3600)
  const minutes = Math.floor((totalSeconds % 3600) / 60)
  const remainingSeconds = totalSeconds % 60
  const clock = [hours, minutes, remainingSeconds]
    .map((part) => String(part).padStart(2, '0'))
    .join(':')
  return days > 0 ? `${days}d ${clock}` : clock
}
