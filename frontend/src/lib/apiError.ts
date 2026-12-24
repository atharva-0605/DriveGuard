const FIELD_LABELS: Record<string, string> = {
  driver_identifier: 'Driver identifier',
  display_name: 'Display name',
  full_name: 'Full name',
  email: 'Email address',
  password: 'Password',
  current_password: 'Current password',
  new_password: 'New password',
}

function humanizeField(loc?: Array<string | number>): string | null {
  if (!Array.isArray(loc) || loc.length === 0) return null
  const meaningful = loc.filter((part) => part !== 'body' && part !== 'query' && part !== 'path')
  const last = meaningful[meaningful.length - 1]
  if (last === undefined) return null
  const key = String(last)
  return FIELD_LABELS[key] ?? key.replace(/_/g, ' ')
}

function humanizeValidationMessage(field: string | null, rawMsg: string, type?: string): string {
  const msg = rawMsg.trim()
  const prefix = field ? `${field}: ` : ''

  if (type === 'string_too_short' || /at least \d+ character/i.test(msg)) {
    const match = msg.match(/at least (\d+) character/i)
    const min = match ? Number(match[1]) : 1
    if (min <= 1) {
      return field ? `${field} cannot be empty.` : 'This field cannot be empty.'
    }
    return `${prefix}Must be at least ${min} characters.`
  }

  if (type === 'string_pattern_mismatch' || /string should match pattern/i.test(msg)) {
    if (field === 'Driver identifier') {
      return 'Driver identifier may only contain letters, numbers, underscores (_), and hyphens (-).'
    }
    return `${prefix}Contains invalid characters.`
  }

  if (type === 'string_too_long' || /at most \d+ character/i.test(msg)) {
    const match = msg.match(/at most (\d+) character/i)
    if (match) {
      return `${prefix}Must be at most ${match[1]} characters.`
    }
  }

  if (type === 'missing' || /field required/i.test(msg)) {
    return field ? `${field} is required.` : 'Required field is missing.'
  }

  const cleaned = msg.replace(/^Value error,\s*/i, '')
  return field && !cleaned.toLowerCase().startsWith(field.toLowerCase())
    ? `${prefix}${cleaned}`
    : cleaned
}

/**
 * Convert FastAPI error payloads (string, Pydantic 422 validation list, or object)
 * into clean, readable user-facing error text.
 */
export function formatApiErrorDetail(rawDetail: unknown, status: number): string {
  if (typeof rawDetail === 'string' && rawDetail.trim()) {
    return rawDetail.trim()
  }

  if (Array.isArray(rawDetail)) {
    const messages = rawDetail
      .map((item) => {
        if (typeof item === 'string') return item.trim()
        if (item && typeof item === 'object') {
          const entry = item as {
            loc?: Array<string | number>
            msg?: unknown
            message?: unknown
            type?: string
          }
          const rawMsg =
            typeof entry.msg === 'string'
              ? entry.msg
              : typeof entry.message === 'string'
                ? entry.message
                : ''
          if (!rawMsg) return null
          return humanizeValidationMessage(humanizeField(entry.loc), rawMsg, entry.type)
        }
        return null
      })
      .filter((msg): msg is string => Boolean(msg))

    if (messages.length > 0) {
      return Array.from(new Set(messages)).join(' ')
    }
  }

  if (rawDetail && typeof rawDetail === 'object') {
    const obj = rawDetail as { message?: unknown; detail?: unknown }
    if (typeof obj.message === 'string' && obj.message.trim()) return obj.message.trim()
    if (typeof obj.detail === 'string' && obj.detail.trim()) return obj.detail.trim()
  }

  return `Request failed (${status})`
}
