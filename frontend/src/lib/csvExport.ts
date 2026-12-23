export interface CsvColumn<T> {
  header: string
  value: (row: T) => string | number | boolean | null | undefined
}

const FORMULA_TRIGGER_RE = /^[\t\r ]*[=+\-@]/

/**
 * Neutralize CSV/spreadsheet formula injection and apply strict RFC-4180 quoting.
 */
export function sanitizeAndEscapeCsvCell(
  raw: string | number | boolean | null | undefined,
): string {
  if (raw === null || raw === undefined) return ''
  let text = String(raw)
  if (FORMULA_TRIGGER_RE.test(text)) {
    text = `'${text}`
  }
  if (/[",\r\n]/.test(text)) {
    return `"${text.replaceAll('"', '""')}"`
  }
  return text
}

export function buildCsvContent<T>(rows: readonly T[], columns: readonly CsvColumn<T>[]): string {
  const headerLine = columns.map((col) => sanitizeAndEscapeCsvCell(col.header)).join(',')
  const bodyLines = rows.map((row) =>
    columns.map((col) => sanitizeAndEscapeCsvCell(col.value(row))).join(','),
  )
  return [headerLine, ...bodyLines].join('\r\n')
}

export function downloadCsvFile<T>(
  filename: string,
  rows: readonly T[],
  columns: readonly CsvColumn<T>[],
): void {
  const csv = buildCsvContent(rows, columns)
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.setAttribute('download', filename)
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  window.setTimeout(() => URL.revokeObjectURL(url), 100)
}
