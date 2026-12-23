import { apiRequest, setInMemoryCsrfToken } from '@/api/client'
import type {
  AuthStatusResponse,
  BiometricAuthStatusResponse,
  CalibrationStatusResponse,
  DriverDeletionResponse,
  DriverProfileResponse,
  EnrollmentStatusResponse,
  HealthResponse,
  LaunchSnakeFromMonitoringResponse,
  MonitoringActionResponse,
  MonitoringSessionStatusResponse,
  MonitoringStopResponse,
  PaginatedIncidentsResponse,
  PaginatedSessionsResponse,
  ReadinessResponse,
  RestRecommendationResponse,
  RiskSnapshotResponse,
  AlertEventResponse,
  SafetyAnalyticsOverviewResponse,
  SessionDeletionResponse,
  SessionDetailResponse,
  SessionSummaryResponse,
  SnakeGameActivityResponse,
  SnakeGameRuntimeStatusResponse,
  UserAccountResponse,
  WorkflowActionResponse,
} from '@/types/api'

export const healthApi = {
  getHealth: () => apiRequest<HealthResponse>('/api/v1/health', { skipUnauthorizedNotify: true }),
  getReadiness: () => apiRequest<ReadinessResponse>('/api/v1/ready', { skipUnauthorizedNotify: true }),
}

export const authApi = {
  register: (payload: { full_name: string; email: string; password: string }) =>
    apiRequest<UserAccountResponse>('/api/v1/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
      skipUnauthorizedNotify: true,
    }),

  login: async (payload: { email: string; password: string }) => {
    const data = await apiRequest<AuthStatusResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
      skipUnauthorizedNotify: true,
    })
    setInMemoryCsrfToken(data.csrf_token)
    return data
  },

  logout: async () => {
    try {
      return await apiRequest<{ logged_out: boolean; message: string }>('/api/v1/auth/logout', {
        method: 'POST',
        skipUnauthorizedNotify: true,
      })
    } finally {
      setInMemoryCsrfToken(null)
    }
  },

  me: () =>
    apiRequest<UserAccountResponse>('/api/v1/auth/me', {
      skipUnauthorizedNotify: true,
    }),

  changePassword: async (payload: { current_password: string; new_password: string }) => {
    const res = await apiRequest<{ changed: boolean; revoked_sessions: number; message: string }>(
      '/api/v1/auth/change-password',
      {
        method: 'POST',
        body: JSON.stringify(payload),
        skipUnauthorizedNotify: true,
      },
    )
    setInMemoryCsrfToken(null)
    return res
  },
}

export const driversApi = {
  list: () => apiRequest<DriverProfileResponse[]>('/api/v1/drivers'),

  get: (driverId: string) =>
    apiRequest<DriverProfileResponse>(`/api/v1/drivers/${encodeURIComponent(driverId)}`),

  create: (payload: { driver_identifier: string; display_name: string }) =>
    apiRequest<DriverProfileResponse>('/api/v1/drivers', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  remove: (
    driverId: string,
    payload: { confirm: boolean; delete_local_files: boolean },
  ) =>
    apiRequest<DriverDeletionResponse>(`/api/v1/drivers/${encodeURIComponent(driverId)}`, {
      method: 'DELETE',
      body: JSON.stringify(payload),
    }),

  startEnrollment: (
    driverId: string,
    payload: { consent_confirmed: boolean; overwrite?: boolean; target_samples?: number | null },
  ) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/enroll/start`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  getEnrollmentStatus: (driverId: string) =>
    apiRequest<EnrollmentStatusResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/enroll/status`,
    ),

  cancelEnrollment: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/enroll/cancel`,
      { method: 'POST' },
    ),

  startBiometricAuth: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/authenticate/start`,
      { method: 'POST' },
    ),

  getBiometricAuthStatus: (driverId: string) =>
    apiRequest<BiometricAuthStatusResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/authenticate/status`,
    ),

  cancelBiometricAuth: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/authenticate/cancel`,
      { method: 'POST' },
    ),

  getCalibrationStatus: (driverId: string) =>
    apiRequest<CalibrationStatusResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/calibration/status`,
    ),

  startFatigueCalibration: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/calibration/fatigue/start`,
      { method: 'POST' },
    ),

  startAttentionCalibration: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/calibration/attention/start`,
      { method: 'POST' },
    ),

  cancelCalibration: (driverId: string) =>
    apiRequest<WorkflowActionResponse>(
      `/api/v1/drivers/${encodeURIComponent(driverId)}/calibration/cancel`,
      { method: 'POST' },
    ),
}

export const monitoringApi = {
  start: (payload: { driver_identifier: string; mute_alerts?: boolean }) =>
    apiRequest<MonitoringActionResponse>('/api/v1/monitoring/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  status: () => apiRequest<MonitoringSessionStatusResponse>('/api/v1/monitoring/status'),

  stop: () =>
    apiRequest<MonitoringStopResponse>('/api/v1/monitoring/stop', {
      method: 'POST',
    }),

  acknowledgeAlert: () =>
    apiRequest<MonitoringActionResponse>('/api/v1/monitoring/alerts/acknowledge', {
      method: 'POST',
    }),

  reportBreak: () =>
    apiRequest<MonitoringActionResponse>('/api/v1/monitoring/rest/report-break', {
      method: 'POST',
    }),

  setAudioMuted: (muted: boolean) =>
    apiRequest<MonitoringActionResponse>('/api/v1/monitoring/audio', {
      method: 'POST',
      body: JSON.stringify({ muted }),
    }),

  launchSnakeFromRestIntervention: (parkedConfirmed: boolean) =>
    apiRequest<LaunchSnakeFromMonitoringResponse>(
      '/api/v1/monitoring/rest-break/launch-snake',
      {
        method: 'POST',
        body: JSON.stringify({ parked_confirmed: parkedConfirmed }),
      },
    ),

  dismissRestIntervention: () =>
    apiRequest<MonitoringActionResponse>('/api/v1/monitoring/rest-break/dismiss', {
      method: 'POST',
    }),

  summary: () => apiRequest<SessionSummaryResponse | null>('/api/v1/monitoring/summary'),
}

function buildQuery(params: Record<string, string | number | null | undefined>): string {
  const sp = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      sp.set(key, String(value))
    }
  }
  const qs = sp.toString()
  return qs ? `?${qs}` : ''
}

export const analyticsApi = {
  overview: (params?: {
    driver_id?: string
    start_from?: string
    start_to?: string
  }) =>
    apiRequest<SafetyAnalyticsOverviewResponse>(
      `/api/v1/analytics/overview${buildQuery({
        driver_id: params?.driver_id,
        start_from: params?.start_from,
        start_to: params?.start_to,
      })}`,
    ),

  sessions: (params?: {
    driver_id?: string
    start_from?: string
    start_to?: string
    session_status?: string
    search?: string
    sort_by?: string
    sort_dir?: 'asc' | 'desc'
    limit?: number
    offset?: number
  }) =>
    apiRequest<PaginatedSessionsResponse>(
      `/api/v1/analytics/sessions${buildQuery({
        driver_id: params?.driver_id,
        start_from: params?.start_from,
        start_to: params?.start_to,
        session_status: params?.session_status,
        search: params?.search,
        sort_by: params?.sort_by,
        sort_dir: params?.sort_dir,
        limit: params?.limit,
        offset: params?.offset,
      })}`,
    ),

  sessionDetail: (sessionId: string) =>
    apiRequest<SessionDetailResponse>(
      `/api/v1/analytics/sessions/${encodeURIComponent(sessionId)}`,
    ),

  deleteSession: (sessionId: string) =>
    apiRequest<SessionDeletionResponse>(
      `/api/v1/analytics/sessions/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE' },
    ),

  sessionRiskHistory: (sessionId: string, params?: { limit?: number; offset?: number }) =>
    apiRequest<RiskSnapshotResponse[]>(
      `/api/v1/analytics/sessions/${encodeURIComponent(sessionId)}/risk-history${buildQuery({
        limit: params?.limit,
        offset: params?.offset,
      })}`,
    ),

  sessionAlertEvents: (sessionId: string) =>
    apiRequest<AlertEventResponse[]>(
      `/api/v1/analytics/sessions/${encodeURIComponent(sessionId)}/alert-events`,
    ),

  incidents: (params?: {
    driver_id?: string
    category?: string
    severity?: string
    resolution_status?: string
    start_from?: string
    start_to?: string
    search?: string
    limit?: number
    offset?: number
  }) =>
    apiRequest<PaginatedIncidentsResponse>(
      `/api/v1/analytics/incidents${buildQuery({
        driver_id: params?.driver_id,
        category: params?.category,
        severity: params?.severity,
        resolution_status: params?.resolution_status,
        start_from: params?.start_from,
        start_to: params?.start_to,
        search: params?.search,
        limit: params?.limit,
        offset: params?.offset,
      })}`,
    ),

  incidentCategories: (params?: {
    driver_id?: string
    start_from?: string
    start_to?: string
  }) =>
    apiRequest<Record<string, number>>(
      `/api/v1/analytics/incidents/categories${buildQuery({
        driver_id: params?.driver_id,
        start_from: params?.start_from,
        start_to: params?.start_to,
      })}`,
    ),

  restHistory: (params?: {
    driver_id?: string
    start_from?: string
    start_to?: string
    limit?: number
    offset?: number
  }) =>
    apiRequest<RestRecommendationResponse[]>(
      `/api/v1/analytics/rest-history${buildQuery({
        driver_id: params?.driver_id,
        start_from: params?.start_from,
        start_to: params?.start_to,
        limit: params?.limit,
        offset: params?.offset,
      })}`,
    ),
}

export const gamesApi = {
  startSnake: (payload: {
    driver_identifier: string
    parked_confirmed: boolean
    related_session_id?: string | null
  }) =>
    apiRequest<SnakeGameActivityResponse>('/api/v1/games/snake/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  finishSnake: (
    activityId: string,
    payload: { score: number; completion_status: 'completed' | 'cancelled' | 'abandoned' },
  ) =>
    apiRequest<SnakeGameActivityResponse>(
      `/api/v1/games/snake/${encodeURIComponent(activityId)}/finish`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  snakeStatus: () =>
    apiRequest<SnakeGameRuntimeStatusResponse>('/api/v1/games/snake/status'),

  snakeHistory: (params?: { driver_id?: string; limit?: number }) =>
    apiRequest<SnakeGameActivityResponse[]>(
      `/api/v1/games/snake/history${buildQuery({
        driver_id: params?.driver_id,
        limit: params?.limit,
      })}`,
    ),
}
