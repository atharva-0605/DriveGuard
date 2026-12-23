import { type ClassValue, clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatDurationSec(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return '—'
  const total = Math.max(0, Math.round(seconds))
  const hrs = Math.floor(total / 3600)
  const mins = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`
  if (mins > 0) return `${mins}m ${secs}s`
  return `${secs}s`
}

export function formatDateTime(
  iso: string | null | undefined,
  options?: { seconds?: boolean },
): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '—'
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    ...(options?.seconds ? { second: '2-digit' } : {}),
  }).format(date)
}

export function formatDateTimeWithSeconds(iso: string | null | undefined): string {
  return formatDateTime(iso, { seconds: true })
}

export function formatLabel(raw: string | null | undefined): string {
  if (!raw) return '—'
  return raw
    .replace(/_/g, ' ')
    .toLowerCase()
    .replace(/\b\w/g, (ch) => ch.toUpperCase())
}

export function formatIncidentResolutionLabel(
  resolutionStatus: string | null | undefined,
  resolutionReason: string | null | undefined,
  endedAt: string | null | undefined,
  sessionStatus?: string | null | undefined,
): string {
  const status = (resolutionStatus ?? '').trim().toLowerCase()
  const reason = (resolutionReason ?? '').trim().toLowerCase()
  const sessStatus = (sessionStatus ?? '').trim().toLowerCase()
  if (
    reason.includes('unresolved when session ended') ||
    reason === 'session_ended_unresolved' ||
    reason === 'unresolved_at_session_end' ||
    (status !== 'resolved' &&
      status !== 'expired' &&
      endedAt == null &&
      sessStatus !== '' &&
      sessStatus !== 'active')
  ) {
    return 'Unresolved at Session End'
  }
  if (!status && endedAt) {
    return 'Session Ended'
  }
  return formatLabel(resolutionStatus)
}

export interface PasswordStrengthResult {
  score: number // 0 to 4
  label: 'Too short' | 'Weak' | 'Fair' | 'Strong' | 'Very strong'
  checks: {
    minLength: boolean
    hasUpper: boolean
    hasLower: boolean
    hasNumber: boolean
    hasSymbol: boolean
  }
}

export function evaluatePasswordStrength(password: string): PasswordStrengthResult {
  const checks = {
    minLength: password.length >= 12,
    hasUpper: /[A-Z]/.test(password),
    hasLower: /[a-z]/.test(password),
    hasNumber: /\d/.test(password),
    hasSymbol: /[^A-Za-z0-9]/.test(password),
  }

  if (!checks.minLength) {
    return { score: password.length > 0 ? 1 : 0, label: 'Too short', checks }
  }

  const variety = [checks.hasUpper, checks.hasLower, checks.hasNumber, checks.hasSymbol].filter(
    Boolean,
  ).length

  if (variety <= 1) return { score: 2, label: 'Weak', checks }
  if (variety === 2) return { score: 2, label: 'Fair', checks }
  if (variety === 3) return { score: 3, label: 'Strong', checks }
  return { score: 4, label: 'Very strong', checks }
}

export function readCookieValue(name: string): string | null {
  if (typeof document === 'undefined') return null
  const prefix = `${encodeURIComponent(name)}=`
  for (const part of document.cookie.split(';')) {
    const trimmed = part.trim()
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length))
    }
  }
  return null
}
