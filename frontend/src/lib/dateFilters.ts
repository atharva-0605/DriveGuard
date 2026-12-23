export type DatePreset = 'all' | 'today' | 'last_7_days' | 'last_30_days' | 'custom'

export interface DateRangeState {
  preset: DatePreset
  customFrom: string // YYYY-MM-DD (local date)
  customTo: string // YYYY-MM-DD (local date)
}

export const DEFAULT_DATE_RANGE: DateRangeState = {
  preset: 'all',
  customFrom: '',
  customTo: '',
}

function toLocalDateInputValue(d: Date): string {
  const year = d.getFullYear()
  const month = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

export function buildPresetDateRange(preset: DatePreset): DateRangeState {
  if (preset !== 'custom') {
    return { preset, customFrom: '', customTo: '' }
  }
  const today = new Date()
  const weekAgo = new Date()
  weekAgo.setDate(today.getDate() - 6)
  return {
    preset: 'custom',
    customFrom: toLocalDateInputValue(weekAgo),
    customTo: toLocalDateInputValue(today),
  }
}

/**
 * Converts local calendar dates into explicit UTC ISO strings expected by FastAPI analytics endpoints.
 */
export function resolveUtcDateBounds(range: DateRangeState): {
  start_from?: string
  start_to?: string
} {
  const now = new Date()

  if (range.preset === 'all') {
    return {}
  }

  if (range.preset === 'today') {
    const start = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 0, 0, 0, 0)
    const end = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 23, 59, 59, 999)
    return { start_from: start.toISOString(), start_to: end.toISOString() }
  }

  if (range.preset === 'last_7_days') {
    const start = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 6, 0, 0, 0, 0)
    const end = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 23, 59, 59, 999)
    return { start_from: start.toISOString(), start_to: end.toISOString() }
  }

  if (range.preset === 'last_30_days') {
    const start = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 29, 0, 0, 0, 0)
    const end = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 23, 59, 59, 999)
    return { start_from: start.toISOString(), start_to: end.toISOString() }
  }

  let start_from: string | undefined
  let start_to: string | undefined

  if (range.customFrom) {
    const [y, m, d] = range.customFrom.split('-').map(Number)
    if (y && m && d) {
      start_from = new Date(y, m - 1, d, 0, 0, 0, 0).toISOString()
    }
  }
  if (range.customTo) {
    const [y, m, d] = range.customTo.split('-').map(Number)
    if (y && m && d) {
      start_to = new Date(y, m - 1, d, 23, 59, 59, 999).toISOString()
    }
  }

  return { start_from, start_to }
}
