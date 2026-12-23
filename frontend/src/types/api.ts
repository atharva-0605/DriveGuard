export type RuntimeMode =
  | 'idle'
  | 'biometric_enrollment'
  | 'biometric_auth'
  | 'calibrating_fatigue'
  | 'calibrating_attention'
  | 'monitoring'

export interface HealthResponse {
  status: string
  app_name: string
  environment: string
}

export interface ReadinessResponse {
  ready: boolean
  database_connected: boolean
  foreign_keys_enabled: boolean
  journal_mode: string
  runtime_mode: RuntimeMode | string
  camera_status: string
}

export interface UserAccountResponse {
  id: number
  full_name: string
  email: string
  is_active: boolean
  created_at: string
  updated_at: string
  last_login_at: string | null
}

export interface AuthStatusResponse {
  authenticated: boolean
  user: UserAccountResponse
  expires_at: string
  csrf_token: string | null
}

export interface DriverProfileResponse {
  id: number
  user_id: number
  driver_identifier: string
  display_name: string
  biometric_enrollment_status: string
  biometric_consent_at: string | null
  fatigue_calibration_status: string
  attention_calibration_status: string
  local_biometric_present: boolean
  local_fatigue_calibrated: boolean
  local_attention_calibrated: boolean
  is_active: boolean
  created_at: string
  updated_at: string
}

export interface DriverDeletionResponse {
  driver_identifier: string
  database_deleted: boolean
  deleted_files: string[]
  partial_failures: string[]
  fully_deleted: boolean
}

export interface WorkflowActionResponse {
  runtime_mode: string
  driver_identifier: string
  started: boolean
  message: string
}

export interface EnrollmentStatusResponse {
  runtime_mode: string
  driver_identifier: string | null
  active: boolean
  completed: boolean
  captured_samples: number
  target_samples: number
  quality_passed: boolean | null
  message: string
}

export interface BiometricAuthStatusResponse {
  runtime_mode: string
  driver_identifier: string | null
  state: string
  authenticated: boolean
  similarity: number | null
  challenge: string | null
  challenge_index: number | null
  total_challenges: number | null
  remaining_sec: number | null
  proof_ready: boolean
  message: string
}

export interface CalibrationStatusResponse {
  driver_identifier: string
  fatigue_calibrated: boolean
  attention_calibrated: boolean
  active_calibration: 'fatigue' | 'attention' | null
  sample_count: number
  target_samples: number
  valid_duration_sec: number
  target_duration_sec: number
  completed: boolean
  failed: boolean
  message: string
}

export interface SafetyAlertDto {
  alert_id: string
  category: string
  severity: 'info' | 'warning' | 'high' | 'critical' | string
  lifecycle_state: string
  title: string
  message: string
  recommendation: string
  created_at: number
  updated_at: number
  last_notified_at: number
  escalation_count: number
  notification_count: number
  acknowledged_at: number | null
  resolved_at: number | null
  resolution_reason: string
  risk_score: number | null
  risk_level: string | null
  evidence: string[]
  is_integrity_alert: boolean
}

export interface SafetyIncidentDto {
  incident_id: string
  driver_id: string
  session_id: string
  category: string
  initial_severity: string
  max_severity: string
  lifecycle_state: string
  started_at: number
  updated_at: number
  ended_at: number | null
  duration_sec: number
  initial_risk_score: number | null
  peak_risk_score: number | null
  escalation_count: number
  notification_count: number
  acknowledged: boolean
  resolution_reason: string
  evidence: string[]
  recommendation: string
  is_integrity_incident: boolean
}

export interface LiveTelemetryMessage {
  type: 'telemetry'
  mode: 'monitoring'
  session_id: string
  driver_id: string
  timestamp_monotonic: number
  session_duration_sec: number
  tracking_valid: boolean
  fatigue: {
    state: string
    ear: number | null
    mar: number | null
    calibrated: boolean
    eye_state: string | null
    blink_count: number
    blinks_per_min: number
    prolonged_closure_active: boolean
    current_closure_sec: number
    yawn_count: number
    perclos: number | null
    perclos_coverage: number | null
    message: string
  }
  attention: {
    state: string
    direction: string
    calibrated: boolean
    relative_pose: {
      yaw: number
      pitch: number
      roll: number
    } | null
    looking_away_sec: number
    nod_count: number
    absence_sec: number
    message: string
  }
  object_detection: {
    status: string
    phone_count: number
    detections: Array<{ class_name: string; confidence: number; bbox: number[] }>
    inference_ms: number
  } | null
  phone_activity: {
    state: string
    subtype: string
    observation_fresh: boolean
    current_duration_sec: number
    event_count: number
    evidence: string[]
  } | null
  risk: {
    risk_score: number | null
    is_partial_score: boolean
    risk_level: 'low' | 'moderate' | 'high' | 'critical' | null
    availability: string
    trend: string
    current_level_duration_sec: number
    dominant_factors: string[]
    applied_overrides: string[]
    integrity_conditions: string[]
    components: {
      fatigue: number | null
      attention: number | null
      phone_activity: number | null
    }
    message: string
  } | null
  alerts: {
    primary_alert: SafetyAlertDto | null
    active_alerts: SafetyAlertDto[]
    active_incidents: SafetyIncidentDto[]
    rest_recommendation: {
      state: string
      active: boolean
      message: string
      reasons: string[]
      continuous_unsafe_sec?: number
      intervention_active?: boolean
      intervention_episode_id?: number
      intervention_triggers?: string[]
    }
    audio_muted: boolean
    buzzer_active?: boolean
    buzzer_pattern?: string | null
    buzzer_category?: string | null
    total_unique_alerts: number
    total_escalations: number
    total_audio_played: number
  } | null
  performance: {
    preview_fps: number
    monitoring_hz: number
    combined_inference_ms: number
    yolo_hz: number
    yolo_ms: number
  }
}

export interface WsConnectedMessage {
  type: 'connected'
  mode: string
  session_id: string | null
  driver_id: string | null
  camera_status: string
  latest_telemetry: LiveTelemetryMessage | null
}

export interface WsBiometricAuthMessage {
  type: 'biometric_auth'
  driver_id: string | null
  state: string
  authenticated: boolean
  similarity: number | null
  challenge: string | null
  remaining_sec: number | null
  message: string
}

export interface WsEnrollmentMessage {
  type: 'enrollment'
  driver_id: string | null
  completed: boolean
  captured_samples: number
  target_samples: number
  message: string
}

export interface WsCalibrationMessage {
  type: 'calibration'
  kind: 'fatigue' | 'attention'
  driver_id: string
  completed: boolean
  failed: boolean
  sample_count: number
  target_samples: number
  valid_duration_sec: number
  target_duration_sec: number
  message: string
}

export interface WsCameraErrorMessage {
  type: 'camera_error'
  message: string
}

export interface WsSessionEndedMessage {
  type: 'session_ended'
  session_id: string
  driver_id: string
  final_status: string
}

export interface WsSnakePoseMessage {
  type: 'snake_pose'
  activity_id: string
  driver_id: string | null
  tracking_valid: boolean
  tracking_status: string
  calibrated: boolean
  neutral_initialized: boolean
  direction: 'LEFT' | 'RIGHT' | 'UP' | 'DOWN' | 'NEUTRAL' | 'UNAVAILABLE'
  relative_yaw: number
  relative_pitch: number
  timestamp_monotonic: number
  message: string
}

export interface WsSnakeGameEndedMessage {
  type: 'snake_game_ended'
  activity_id: string
  completion_status: string
  score: number
}

export type TelemetrySocketPayload =
  | WsConnectedMessage
  | LiveTelemetryMessage
  | WsBiometricAuthMessage
  | WsEnrollmentMessage
  | WsCalibrationMessage
  | WsCameraErrorMessage
  | WsSessionEndedMessage
  | WsSnakePoseMessage
  | WsSnakeGameEndedMessage

export interface MonitoringSessionStatusResponse {
  runtime_mode: string
  active: boolean
  session_id: string | null
  driver_identifier: string | null
  started_at: string | null
  duration_seconds: number
  audio_muted: boolean
  preview_fps: number
  monitoring_hz: number
  yolo_hz: number
  latest_telemetry: LiveTelemetryMessage | null
}

export interface MonitoringActionResponse {
  success: boolean
  message: string
  data: Record<string, unknown> | null
}

export interface MonitoringStopResponse {
  session_id: string
  driver_identifier: string
  final_status: string
  termination_reason: string
  started_at: string
  ended_at: string
  duration_seconds: number
  total_incidents: number
  total_alerts: number
  rest_recommendation_count: number
  persistence_metrics: {
    write_batches: number
    snapshots_written: number
    incidents_written: number
    alert_events_written: number
    rest_records_written: number
    coalesced_snapshots: number
    failed_batches: number
    last_error: string | null
    unflushed_critical_items: number
    unflushed_snapshots: number
    worker_running: boolean
  }
  unflushed_warnings: string[]
}

export interface SessionSummaryResponse {
  id: string
  driver_pk: number
  started_at: string
  ended_at: string | null
  duration_seconds: number
  session_status: string
  termination_reason: string
  driver_authentication_status: string
  average_risk_score: number | null
  maximum_risk_score: number | null
  valid_risk_observation_count: number
  partial_risk_observation_count: number
  low_risk_duration: number
  moderate_risk_duration: number
  high_risk_duration: number
  critical_risk_duration: number
  partial_monitoring_duration: number
  unavailable_monitoring_duration: number
  total_incidents: number
  total_alerts: number
  rest_recommendation_count: number
}

export interface PaginatedSessionsResponse {
  items: SessionSummaryResponse[]
  limit: number
  offset: number
  count: number
  total?: number
}

export interface IncidentResponse {
  incident_identifier: string
  monitoring_session_id: string
  driver_pk: number
  category: string
  initial_severity: string
  max_severity: string
  started_at: string
  ended_at: string | null
  duration_seconds: number
  initial_risk_score: number | null
  peak_risk_score: number | null
  supporting_risk_factors: string[]
  monitoring_availability: string
  escalation_count: number
  notification_count: number
  acknowledged: boolean
  resolution_status: string
  resolution_reason: string
  recommendation: string
  is_integrity_incident: boolean
}

export interface PaginatedIncidentsResponse {
  items: IncidentResponse[]
  limit: number
  offset: number
  count: number
  total?: number
}

export interface AlertEventResponse {
  alert_identifier: string
  monitoring_session_id: string
  category: string
  severity: string
  event_type: string
  sequence_number: number
  message: string
  recommendation: string
  observed_risk_score: number | null
  notification_status: string
  occurred_at: string
}

export interface RiskSnapshotResponse {
  observed_at: string
  risk_score: number | null
  risk_level: string | null
  monitoring_availability: string
  is_partial_score: boolean
  fatigue_component_score: number | null
  attention_component_score: number | null
  phone_activity_component_score: number | null
  risk_trend: string
  dominant_risk_factors: string[]
}

export interface RestRecommendationResponse {
  monitoring_session_id: string
  driver_pk: number
  recommendation_reason: string
  recommendation_status: string
  recommended_at: string
  break_reported_at: string | null
  reassessment_required_at: string | null
}

export interface SessionDetailResponse {
  session: SessionSummaryResponse
  incidents: IncidentResponse[]
  alert_events: AlertEventResponse[]
  risk_snapshots: RiskSnapshotResponse[]
  rest_recommendations: RestRecommendationResponse[]
}

export interface SessionDeletionResponse {
  session_id: string
  deleted: boolean
}

export interface SafetyAnalyticsOverviewResponse {
  total_sessions: number
  total_monitoring_duration_sec: number
  low_risk_duration_sec: number
  moderate_risk_duration_sec: number
  high_risk_duration_sec: number
  critical_risk_duration_sec: number
  partial_monitoring_duration_sec: number
  unavailable_monitoring_duration_sec: number
  valid_risk_observation_count: number
  partial_risk_observation_count: number
  average_valid_risk_score: number | null
  maximum_valid_risk_score: number | null
  incident_counts_by_category: Record<string, number>
}

export interface SnakeGameActivityResponse {
  id: string
  driver_identifier: string
  display_name: string
  monitoring_session_id: string | null
  rest_recommendation_id: number | null
  parked_confirmed: boolean
  verification_note: string
  started_at: string
  ended_at: string | null
  duration_seconds: number
  score: number
  target_score: number
  completion_status: 'active' | 'completed' | 'cancelled' | 'abandoned' | string
  disclaimer: string
}

export interface SnakeGameRuntimeStatusResponse {
  runtime_mode: string
  active: boolean
  activity_id: string | null
  driver_identifier: string | null
  latest_pose: WsSnakePoseMessage | null
}

export interface LaunchSnakeFromMonitoringResponse {
  monitoring_stop: MonitoringStopResponse
  snake_activity: SnakeGameActivityResponse
}
