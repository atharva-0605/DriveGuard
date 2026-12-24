import { formatApiErrorDetail } from '@/lib/apiError'
import { readCookieValue } from '@/lib/utils'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')
const CSRF_COOKIE_NAME = 'safedrive_csrf'

export class ApiError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

let inMemoryCsrfToken: string | null = null
let unauthorizedListener: (() => void) | null = null

export function setInMemoryCsrfToken(token: string | null) {
  inMemoryCsrfToken = token
}

export function registerUnauthorizedHandler(handler: (() => void) | null) {
  unauthorizedListener = handler
}

export function getApiUrl(path: string): string {
  return `${API_BASE}${path}`
}

export function getWebSocketUrl(path: string): string {
  const configuredWs = (import.meta.env.VITE_WS_BASE_URL || '').replace(/\/$/, '')
  if (configuredWs) {
    return `${configuredWs}${path}`
  }
  if (API_BASE) {
    return `${API_BASE.replace(/^http/, 'ws')}${path}`
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}${path}`
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { skipUnauthorizedNotify?: boolean } = {},
): Promise<T> {
  const { skipUnauthorizedNotify = false, headers: rawHeaders, method = 'GET', ...rest } = options
  const upperMethod = method.toUpperCase()
  const headers = new Headers(rawHeaders)

  if (!headers.has('Content-Type') && rest.body !== undefined) {
    headers.set('Content-Type', 'application/json')
  }

  if (!['GET', 'HEAD', 'OPTIONS'].includes(upperMethod)) {
    const csrf = readCookieValue(CSRF_COOKIE_NAME) || inMemoryCsrfToken
    if (csrf) {
      headers.set('X-CSRF-Token', csrf)
    }
  }

  const response = await fetch(getApiUrl(path), {
    method: upperMethod,
    credentials: 'include',
    headers,
    ...rest,
  })

  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const parsed = (await response.json()) as { detail?: unknown; message?: unknown }
      if (parsed?.detail !== undefined) {
        detail = formatApiErrorDetail(parsed.detail, response.status)
      } else if (parsed?.message !== undefined) {
        detail = formatApiErrorDetail(parsed.message, response.status)
      }
    } catch {
      // Non-JSON error body; keep status summary.
    }
    if (response.status === 401 && !skipUnauthorizedNotify) {
      unauthorizedListener?.()
    }
    throw new ApiError(response.status, detail)
  }

  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}
