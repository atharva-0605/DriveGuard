import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  Bell,
  Camera,
  CheckCircle2,
  Coffee,
  Eye,
  Gamepad2,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Square,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { driversApi, monitoringApi } from '@/api/endpoints'
import { CameraPreviewCanvas } from '@/components/monitoring/CameraPreviewCanvas'
import { RiskGauge } from '@/components/monitoring/RiskGauge'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Switch } from '@/components/ui/switch'
import { useToast } from '@/components/ui/toast'
import { useMonitoringStreams } from '@/hooks/useMonitoringStreams'
import { formatDurationSec, formatLabel } from '@/lib/utils'
import type {
  BiometricAuthStatusResponse,
  MonitoringStopResponse,
  SafetyAlertDto,
} from '@/types/api'

function severityBadgeVariant(severity: string) {
  const s = severity.toLowerCase()
  if (s === 'critical') return 'critical' as const
  if (s === 'high') return 'high' as const
  if (s === 'warning') return 'moderate' as const
  return 'primary' as const
}

function fatigueBadgeVariant(state: string | null | undefined) {
  const s = (state ?? '').toLowerCase()
  if (!s) return 'neutral' as const
  if (s === 'high_fatigue' || s === 'prolonged_closure') return 'critical' as const
  if (s === 'elevated_fatigue') return 'moderate' as const
  if (s === 'normal') return 'low' as const
  if (s.includes('unavailable') || s === 'unknown' || s === 'degraded') return 'moderate' as const
  return 'neutral' as const
}

function attentionBadgeVariant(state: string | null | undefined) {
  const s = (state ?? '').toLowerCase()
  if (!s) return 'neutral' as const
  if (s === 'sustained_looking_away' || s === 'driver_absent' || s === 'repeated_head_nodding') {
    return 'high' as const
  }
  if (s === 'attentive') return 'low' as const
  if (s === 'looking_away' || s.includes('unavailable') || s === 'unknown') return 'moderate' as const
  return 'neutral' as const
}

function phoneStateVariant(state: string) {
  const s = state.toLowerCase()
  if (s === 'sustained_suspected_usage') return 'critical' as const
  if (s === 'possible_phone_usage') return 'high' as const
  if (s === 'phone_present') return 'primary' as const
  if (s === 'no_phone_detected') return 'low' as const
  if (s.includes('unavailable') || s === 'degraded') return 'moderate' as const
  return 'neutral' as const
}

function componentBarColor(val: number | null) {
  if (val == null) return 'bg-slate-300'
  if (val >= 75) return 'bg-red-500'
  if (val >= 50) return 'bg-orange-500'
  if (val >= 25) return 'bg-amber-500'
  return 'bg-emerald-500'
}

export function LiveMonitoringPage() {
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const { pushToast } = useToast()

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const statusQuery = useQuery({
    queryKey: ['monitoring', 'status'],
    queryFn: () => monitoringApi.status(),
  })

  const drivers = driversQuery.data ?? []
  const enrolledDrivers = drivers.filter((d) => d.local_biometric_present)
  const serverStatus = statusQuery.data

  const [selectedDriverId, setSelectedDriverId] = useState('')
  const [authInProgress, setAuthInProgress] = useState(false)
  const [authStatus, setAuthStatus] = useState<BiometricAuthStatusResponse | null>(null)
  const [sessionOverride, setSessionOverride] = useState<'active' | 'stopped' | null>(null)
  const [audioMutedOverride, setAudioMutedOverride] = useState<boolean | null>(null)
  const [busyAction, setBusyAction] = useState(false)
  const [stopSummary, setStopSummary] = useState<MonitoringStopResponse | null>(null)
  const [interventionParkedConfirmed, setInterventionParkedConfirmed] = useState(false)
  const [dismissedInterventionEpisode, setDismissedInterventionEpisode] = useState<number | null>(
    null,
  )

  const autoStartedForAttemptRef = useRef(false)

  const monitoringActive =
    sessionOverride === 'active'
      ? true
      : sessionOverride === 'stopped'
        ? false
        : Boolean(serverStatus?.active)

  const activeSessionId = monitoringActive ? (serverStatus?.session_id ?? null) : null
  const audioMuted = audioMutedOverride ?? serverStatus?.audio_muted ?? false

  const effectiveDriverId =
    selectedDriverId ||
    (monitoringActive && serverStatus?.driver_identifier
      ? serverStatus.driver_identifier
      : (enrolledDrivers[0]?.driver_identifier ?? drivers[0]?.driver_identifier ?? ''))

  const startSessionWithProof = useCallback(
    async (driverId: string) => {
      setBusyAction(true)
      try {
        await monitoringApi.start({
          driver_identifier: driverId,
          mute_alerts: audioMuted,
        })
        setAuthInProgress(false)
        setSessionOverride('active')
        setStopSummary(null)
        setInterventionParkedConfirmed(false)
        setDismissedInterventionEpisode(null)
        queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
        queryClient.invalidateQueries({ queryKey: ['monitoring-status'] })
        pushToast({
          title: 'Live monitoring started',
          description: `Session active for ${driverId}.`,
          tone: 'success',
        })
      } catch (err) {
        autoStartedForAttemptRef.current = false
        setAuthInProgress(false)
        pushToast({
          title: 'Failed to start session',
          description: err instanceof ApiError ? err.message : 'Unable to start monitoring.',
          tone: 'error',
        })
      } finally {
        setBusyAction(false)
      }
    },
    [audioMuted, queryClient, pushToast],
  )

  const streamsEnabled = authInProgress || monitoringActive
  const streams = useMonitoringStreams(streamsEnabled, {
    onBiometricAuth: (evt) => {
      if (!authInProgress) return
      if (evt.driver_id && evt.driver_id !== effectiveDriverId) return

      setAuthStatus((prev) => ({
        runtime_mode: 'biometric_auth',
        driver_identifier: evt.driver_id ?? effectiveDriverId,
        state: evt.state,
        authenticated: evt.authenticated,
        similarity: evt.similarity,
        challenge: evt.challenge,
        challenge_index: prev?.challenge_index ?? null,
        total_challenges: prev?.total_challenges ?? null,
        remaining_sec: evt.remaining_sec,
        proof_ready: evt.authenticated,
        message: evt.message,
      }))

      if (evt.authenticated && !autoStartedForAttemptRef.current) {
        autoStartedForAttemptRef.current = true
        void startSessionWithProof(effectiveDriverId)
      } else if (
        ['unknown_driver', 'authentication_failed', 'timeout'].includes(evt.state.toLowerCase())
      ) {
        setAuthInProgress(false)
        pushToast({
          title: 'Biometric authentication did not pass',
          description: evt.message,
          tone: 'warning',
        })
      }
    },
  })

  // Poll REST biometric auth status while verifying liveness
  useEffect(() => {
    if (!authInProgress || !effectiveDriverId) return
    const timer = window.setInterval(async () => {
      try {
        const res = await driversApi.getBiometricAuthStatus(effectiveDriverId)
        setAuthStatus(res)
        if (res.proof_ready && !autoStartedForAttemptRef.current) {
          autoStartedForAttemptRef.current = true
          void startSessionWithProof(effectiveDriverId)
        } else if (
          ['unknown_driver', 'authentication_failed', 'timeout'].includes(res.state.toLowerCase())
        ) {
          setAuthInProgress(false)
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 800)
    return () => window.clearInterval(timer)
  }, [authInProgress, effectiveDriverId, startSessionWithProof])

  const handleStartVerification = async () => {
    if (!effectiveDriverId) return
    streams.clearWorkflowEvents()
    setStopSummary(null)
    setAuthStatus(null)
    setSessionOverride(null)
    autoStartedForAttemptRef.current = false
    setBusyAction(true)
    try {
      await driversApi.startBiometricAuth(effectiveDriverId)
      setAuthInProgress(true)
    } catch (err) {
      pushToast({
        title: 'Cannot start biometric gate',
        description: err instanceof ApiError ? err.message : 'Unable to initialize camera.',
        tone: 'error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const handleCancelVerification = async () => {
    if (!effectiveDriverId) return
    setBusyAction(true)
    try {
      await driversApi.cancelBiometricAuth(effectiveDriverId)
    } catch {
      // Safe cancel
    } finally {
      setAuthInProgress(false)
      setBusyAction(false)
    }
  }

  const handleStopMonitoring = async () => {
    setBusyAction(true)
    try {
      const stopped = await monitoringApi.stop()
      streams.clearWorkflowEvents()
      setSessionOverride('stopped')
      setAudioMutedOverride(null)
      setInterventionParkedConfirmed(false)
      setDismissedInterventionEpisode(null)
      setStopSummary(stopped)
      queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
      queryClient.invalidateQueries({ queryKey: ['monitoring-status'] })
      queryClient.invalidateQueries({ queryKey: ['analytics'] })
      queryClient.invalidateQueries({ queryKey: ['sessions'] })
      queryClient.invalidateQueries({ queryKey: ['incidents'] })
      pushToast({
        title: 'Monitoring session saved',
        description: `Recorded ${formatDurationSec(stopped.duration_seconds)} in SQLite.`,
        tone: 'success',
      })
    } catch (err) {
      pushToast({
        title: 'Stop failed',
        description: err instanceof ApiError ? err.message : 'Unable to stop monitoring.',
        tone: 'error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const handleToggleMute = async (muted: boolean) => {
    const prev = audioMuted
    setAudioMutedOverride(muted)
    try {
      await monitoringApi.setAudioMuted(muted)
      pushToast({
        title: muted ? 'Audio alerts muted' : 'Audio alerts enabled',
        tone: 'info',
      })
    } catch (err) {
      setAudioMutedOverride(prev)
      pushToast({
        title: 'Unable to update audio state',
        description: err instanceof ApiError ? err.message : 'Failed to update audio alerts.',
        tone: 'error',
      })
    }
  }

  const handleAcknowledgeAlert = async () => {
    try {
      const res = await monitoringApi.acknowledgeAlert()
      pushToast({ title: 'Alert acknowledged', description: res.message, tone: 'info' })
    } catch (err) {
      pushToast({
        title: 'Acknowledge failed',
        description: err instanceof ApiError ? err.message : 'No alert acknowledged.',
        tone: 'error',
      })
    }
  }

  const handleReportBreak = async () => {
    if (!monitoringActive || !alertsState?.rest_recommendation?.active || busyAction) return
    setBusyAction(true)
    try {
      const res = await monitoringApi.reportBreak()
      queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
      const accepted = res.data?.accepted !== false
      pushToast({
        title: accepted ? 'Break recorded' : 'Break already recorded',
        description: res.message,
        tone: accepted ? 'success' : 'info',
      })
    } catch (err) {
      pushToast({
        title: 'Unable to report break',
        description: err instanceof ApiError ? err.message : 'Request failed.',
        tone: 'error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const handleLaunchSnakeFromIntervention = async () => {
    if (!monitoringActive || !interventionParkedConfirmed) return
    setBusyAction(true)
    try {
      const handover = await monitoringApi.launchSnakeFromRestIntervention(true)
      streams.clearWorkflowEvents()
      setSessionOverride('stopped')
      setAudioMutedOverride(null)
      setInterventionParkedConfirmed(false)
      setDismissedInterventionEpisode(null)
      setStopSummary(handover.monitoring_stop)
      queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
      queryClient.invalidateQueries({ queryKey: ['monitoring-status'] })
      queryClient.invalidateQueries({ queryKey: ['analytics'] })
      queryClient.invalidateQueries({ queryKey: ['sessions'] })
      queryClient.invalidateQueries({ queryKey: ['incidents'] })
      queryClient.invalidateQueries({ queryKey: ['games', 'snake'] })
      pushToast({
        title: 'Monitoring stopped — Launching Snake break',
        description: `Session ${handover.monitoring_stop.session_id} saved and camera handed over safely.`,
        tone: 'success',
      })
      void navigate(
        `/rest-activity?driver=${encodeURIComponent(handover.snake_activity.driver_identifier)}&session=${encodeURIComponent(handover.monitoring_stop.session_id)}&activity=${encodeURIComponent(handover.snake_activity.id)}&fromIntervention=1`,
      )
    } catch (err) {
      pushToast({
        title: 'Unable to launch Snake challenge',
        description: err instanceof ApiError ? err.message : 'Parked confirmation required.',
        tone: 'error',
      })
    } finally {
      setBusyAction(false)
    }
  }

  const selectedDriver =
    drivers.find((d) => d.driver_identifier === effectiveDriverId) ?? null
  const telemetry = monitoringActive
    ? (streams.liveTelemetry ?? (serverStatus?.active ? serverStatus.latest_telemetry : null))
    : null
  const risk = telemetry?.risk ?? null
  const fatigue = telemetry?.fatigue ?? null
  const attention = telemetry?.attention ?? null
  const phoneActivity = telemetry?.phone_activity ?? null
  const alertsState = telemetry?.alerts ?? null
  const isFatigueCalibrated =
    monitoringActive && fatigue ? fatigue.calibrated : (selectedDriver?.local_fatigue_calibrated ?? false)
  const isAttentionCalibrated =
    monitoringActive && attention
      ? attention.calibrated
      : (selectedDriver?.local_attention_calibrated ?? false)
  const primaryAlert: SafetyAlertDto | null = alertsState?.primary_alert ?? null
  const secondaryAlerts = (alertsState?.active_alerts ?? []).filter(
    (a) => a.alert_id !== primaryAlert?.alert_id,
  )
  const restRec = alertsState?.rest_recommendation ?? null
  const interventionEpisodeId = restRec?.intervention_episode_id ?? 0
  const showRestIntervention = Boolean(
    monitoringActive &&
      restRec?.intervention_active &&
      interventionEpisodeId !== dismissedInterventionEpisode,
  )

  return (
    <div className="space-y-4">
      {/* Control Header */}
      <Card>
        <CardContent className="flex flex-col gap-3 p-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-bold tracking-tight text-slate-900">
                Live Driver Monitoring
              </h2>
              {monitoringActive ? (
                <Badge variant="low">Session Active</Badge>
              ) : authInProgress ? (
                <Badge variant="primary">Biometric + Liveness Gate</Badge>
              ) : (
                <Badge variant="neutral">Standby</Badge>
              )}
              {streams.isStale && monitoringActive && (
                <Badge variant="moderate">Telemetry stale — reconnecting</Badge>
              )}
            </div>
            <p className="text-xs text-slate-500">
              {monitoringActive
                ? `Session ID: ${telemetry?.session_id ?? activeSessionId ?? '—'} · Elapsed: ${formatDurationSec(
                    telemetry?.session_duration_sec ?? serverStatus?.duration_seconds ?? 0,
                  )}`
                : 'Biometric recognition and randomized liveness verification are required before starting AI monitoring.'}
            </p>
          </div>

          <div className="flex w-full flex-wrap items-center gap-2.5 lg:w-auto lg:justify-end">
            {!monitoringActive && !authInProgress && (
              <>
                <select
                  aria-label="Select driver for monitoring"
                  value={effectiveDriverId}
                  onChange={(e) => setSelectedDriverId(e.target.value)}
                  className="h-9 w-full min-w-0 truncate whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 sm:w-auto sm:max-w-[300px] sm:text-sm"
                >
                  {drivers.length === 0 ? (
                    <option value="">No registered drivers</option>
                  ) : (
                    drivers.map((d) => (
                      <option key={d.driver_identifier} value={d.driver_identifier}>
                        {d.display_name} ({d.driver_identifier})
                        {d.local_biometric_present ? '' : ' · Unenrolled'}
                      </option>
                    ))
                  )}
                </select>
                <Button
                  variant="brand"
                  size="sm"
                  disabled={!effectiveDriverId || busyAction}
                  onClick={() => void handleStartVerification()}
                >
                  {busyAction ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Play className="h-4 w-4" />
                  )}
                  Authenticate &amp; Start
                </Button>
              </>
            )}

            {authInProgress && (
              <Button
                variant="outline"
                size="sm"
                disabled={busyAction}
                onClick={() => void handleCancelVerification()}
              >
                <XCircle className="h-4 w-4" />
                Cancel Verification
              </Button>
            )}

            {monitoringActive && (
              <div className="flex flex-wrap items-center gap-2 sm:flex-nowrap">
                {alertsState?.buzzer_active && !audioMuted && (
                  <Badge variant="critical" className="shrink-0 whitespace-nowrap animate-pulse">
                    Buzzer Active
                  </Badge>
                )}
                <div className="flex shrink-0 items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs">
                  {audioMuted ? (
                    <VolumeX className="h-4 w-4 text-slate-500" />
                  ) : (
                    <Volume2 className="h-4 w-4 text-blue-600" />
                  )}
                  <span className="whitespace-nowrap font-medium text-slate-700">
                    {audioMuted ? 'Muted' : 'Audio On'}
                  </span>
                  <Switch
                    checked={!audioMuted}
                    onCheckedChange={(checked) => void handleToggleMute(!checked)}
                    aria-label="Toggle audible alerts"
                  />
                </div>
                <Button
                  variant="destructive"
                  size="sm"
                  className="shrink-0 whitespace-nowrap"
                  disabled={busyAction}
                  onClick={() => void handleStopMonitoring()}
                >
                  {busyAction ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Square className="h-4 w-4" />
                  )}
                  Stop Session
                </Button>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Immediate Top Critical / High Alert Banner (Zero-Delay Visibility) */}
      {monitoringActive &&
        primaryAlert &&
        (primaryAlert.severity.toLowerCase() === 'critical' ||
          primaryAlert.severity.toLowerCase() === 'high') && (
          <div
            role="alert"
            className={
              primaryAlert.severity.toLowerCase() === 'critical'
                ? 'flex flex-col gap-3 rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-xs text-red-950 shadow-sm sm:flex-row sm:items-center sm:justify-between'
                : 'flex flex-col gap-3 rounded-xl border border-orange-300 bg-orange-50 px-4 py-3 text-xs text-orange-950 shadow-sm sm:flex-row sm:items-center sm:justify-between'
            }
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle
                className={
                  primaryAlert.severity.toLowerCase() === 'critical'
                    ? 'mt-0.5 h-5 w-5 shrink-0 text-red-600'
                    : 'mt-0.5 h-5 w-5 shrink-0 text-orange-600'
                }
              />
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-bold">{primaryAlert.title}</span>
                  <Badge variant={severityBadgeVariant(primaryAlert.severity)}>
                    {formatLabel(primaryAlert.severity)}
                  </Badge>
                  {telemetry && (
                    <span className="text-[11px] opacity-80">
                      Active{' '}
                      {formatDurationSec(
                        Math.max(0, telemetry.timestamp_monotonic - primaryAlert.created_at),
                      )}
                    </span>
                  )}
                </div>
                <p className="mt-0.5">{primaryAlert.message}</p>
              </div>
            </div>
            <Button
              size="sm"
              variant="outline"
              className="shrink-0 bg-white"
              disabled={Boolean(primaryAlert.acknowledged_at)}
              onClick={() => void handleAcknowledgeAlert()}
            >
              {primaryAlert.acknowledged_at ? 'Acknowledged' : 'Acknowledge'}
            </Button>
          </div>
        )}

      {/* Critical 15s Rest-Break Intervention Prompt (Requires Explicit Parked Confirmation) */}
      {showRestIntervention && restRec && (
        <Card
          role="alertdialog"
          aria-labelledby="rest-intervention-heading"
          className="border-red-300 bg-gradient-to-br from-red-50 via-white to-amber-50/70 shadow-md"
        >
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle
                id="rest-intervention-heading"
                className="flex items-center gap-2 text-red-900"
              >
                <ShieldAlert className="h-5 w-5 text-red-600" />
                Critical Rest-Break Intervention — Pull Over Safely
              </CardTitle>
              <Badge variant="critical">
                Unsafe {(restRec.continuous_unsafe_sec ?? 15).toFixed(1)}s Continuous
              </Badge>
            </div>
            <CardDescription className="text-red-900/90">
              {restRec.message}
              {restRec.intervention_triggers && restRec.intervention_triggers.length > 0
                ? ` Triggers: ${restRec.intervention_triggers.map((t) => formatLabel(t)).join(', ')}.`
                : ''}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <label className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50/80 p-3 text-amber-950">
              <input
                type="checkbox"
                checked={interventionParkedConfirmed}
                onChange={(e) => setInterventionParkedConfirmed(e.target.checked)}
                disabled={busyAction}
                className="mt-0.5 h-4 w-4 rounded border-amber-400 text-blue-600 focus:ring-blue-600"
              />
              <span>
                <strong>Confirm Safely Parked (Required Before Gameplay):</strong> I confirm the
                vehicle is completely stopped and safely parked off the roadway. Confirming stops and
                saves this monitoring session before launching the 10-point Snake break challenge.
              </span>
            </label>

            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
                <Button
                  size="sm"
                  variant="brand"
                  className="w-full sm:w-auto"
                  disabled={!interventionParkedConfirmed || busyAction}
                  onClick={() => void handleLaunchSnakeFromIntervention()}
                >
                  {busyAction ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Gamepad2 className="h-4 w-4" />
                  )}
                  Stop Session &amp; Launch Snake Challenge
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  className="w-full bg-white sm:w-auto"
                  disabled={busyAction}
                  onClick={() => void handleStopMonitoring()}
                >
                  <Coffee className="h-4 w-4" />
                  Stop Monitoring &amp; Take Rest
                </Button>
              </div>
              <Button
                size="sm"
                variant="ghost"
                className="w-full sm:w-auto"
                disabled={busyAction}
                onClick={() => {
                  setInterventionParkedConfirmed(false)
                  setDismissedInterventionEpisode(interventionEpisodeId)
                  void monitoringApi
                    .dismissRestIntervention()
                    .then(() => {
                      queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
                    })
                    .catch(() => {})
                  pushToast({
                    title: 'Snake activity declined',
                    description: 'Please pull over safely and stop monitoring to rest.',
                    tone: 'warning',
                  })
                }}
              >
                Decline Game
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Post-Session Stop Summary */}
      {stopSummary && !monitoringActive && (
        <Card className="border-emerald-200 bg-emerald-50/50">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <CardTitle className="flex items-center gap-2 text-emerald-900">
                <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                Session Completed &amp; Persisted
              </CardTitle>
              <Badge variant="low">{formatLabel(stopSummary.final_status)}</Badge>
            </div>
            <CardDescription className="text-emerald-800/80">
              Session {stopSummary.session_id} for {stopSummary.driver_identifier}
            </CardDescription>
          </CardHeader>
          <CardContent className="grid gap-3 text-xs text-slate-700 sm:grid-cols-4">
            <div className="rounded-lg border border-emerald-100 bg-white p-3">
              <p className="text-slate-500">Duration</p>
              <p className="mt-0.5 text-sm font-semibold">
                {formatDurationSec(stopSummary.duration_seconds)}
              </p>
            </div>
            <div className="rounded-lg border border-emerald-100 bg-white p-3">
              <p className="text-slate-500">Snapshots Saved</p>
              <p className="mt-0.5 text-sm font-semibold">
                {stopSummary.persistence_metrics.snapshots_written}
              </p>
            </div>
            <div className="rounded-lg border border-emerald-100 bg-white p-3">
              <p className="text-slate-500">Incidents / Alerts</p>
              <p className="mt-0.5 text-sm font-semibold">
                {stopSummary.total_incidents} / {stopSummary.total_alerts}
              </p>
            </div>
            <div className="rounded-lg border border-emerald-100 bg-white p-3">
              <p className="text-slate-500">Failed DB Batches</p>
              <p className="mt-0.5 text-sm font-semibold">
                {stopSummary.persistence_metrics.failed_batches}
              </p>
            </div>
            <div className="sm:col-span-4 flex flex-col gap-2 rounded-lg border border-blue-200 bg-blue-50/70 p-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="text-slate-700">
                <p className="font-semibold text-slate-900">
                  {stopSummary.rest_recommendation_count > 0
                    ? 'Fatigue Rest Recommendation Logged — Optional Parked Activity'
                    : 'Optional Parked Rest-Break Activity'}
                </p>
                <p className="text-[11px] text-slate-600">
                  Once safely parked, you can voluntarily try the 10-point head-controlled Snake
                  challenge (not a fitness-to-drive assessment).
                </p>
              </div>
              <Button size="sm" variant="outline" asChild className="bg-white shrink-0">
                <Link
                  to={`/rest-activity?driver=${encodeURIComponent(stopSummary.driver_identifier)}&session=${encodeURIComponent(stopSummary.session_id)}`}
                >
                  Open Snake Challenge
                </Link>
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Hero Row: Binary JPEG Video Feed + Stream Health | Risk Gauge & Primary Alerts */}
      <div className="grid items-start gap-4 lg:grid-cols-12">
        <div className="min-w-0 space-y-4 lg:col-span-6">
          <CameraPreviewCanvas
            bindPreviewImage={streams.bindPreviewImage}
            hasPreviewFrame={streams.hasPreviewFrame}
            previewState={streams.previewState}
            previewFps={streams.clientPreviewFps}
            cameraError={streams.cameraError}
            workflowActive={monitoringActive || authInProgress}
            aspectClassName="aspect-[4/3] max-h-[360px] w-full"
            idleTitle="Camera Preview Idle"
            idleDescription="Click Authenticate & Start above to begin face recognition, randomized liveness verification, and live AI monitoring."
            overlayTopLeft={
              monitoringActive ? (
                <div className="rounded-full bg-emerald-600/90 px-2.5 py-1 text-xs font-medium text-white shadow-sm">
                  DRIVER: {telemetry?.driver_id ?? effectiveDriverId}
                </div>
              ) : authInProgress ? (
                <div className="rounded-full bg-blue-600/90 px-2.5 py-1 text-xs font-medium text-white shadow-sm">
                  LIVENESS CHECK: {effectiveDriverId}
                </div>
              ) : undefined
            }
            overlayBottom={
              authInProgress && authStatus ? (
                <div className="rounded-xl bg-slate-900/80 px-3.5 py-2.5 text-white backdrop-blur-sm">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-blue-300">
                      {authStatus.challenge
                        ? `Challenge: ${formatLabel(authStatus.challenge)}`
                        : formatLabel(authStatus.state)}
                    </span>
                    {authStatus.remaining_sec != null && (
                      <span>{authStatus.remaining_sec.toFixed(1)}s left</span>
                    )}
                  </div>
                  <p className="mt-1 text-xs text-slate-200">{authStatus.message}</p>
                </div>
              ) : undefined
            }
          />

          {/* Liveness Challenge Card when Auth is Active */}
          {authInProgress && (
            <Card className="border-blue-200 bg-blue-50/50">
              <CardContent className="flex flex-col gap-2 p-3.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="space-y-0.5">
                  <p className="flex items-center gap-2 text-sm font-semibold text-blue-900">
                    <ShieldCheck className="h-4 w-4 text-blue-600" />
                    {authStatus?.challenge
                      ? `Action Required: ${formatLabel(authStatus.challenge)}`
                      : `Biometric State: ${formatLabel(authStatus?.state ?? 'starting')}`}
                  </p>
                  <p className="text-xs text-slate-700">
                    {authStatus?.message ?? 'Look naturally into the camera...'}
                  </p>
                </div>
                {authStatus?.similarity != null && (
                  <Badge variant="primary">
                    Similarity: {authStatus.similarity.toFixed(4)}
                  </Badge>
                )}
              </CardContent>
            </Card>
          )}

          {/* Stream Health directly paired under Camera Preview to eliminate vertical void */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex min-w-0 items-center gap-2 whitespace-nowrap text-sm">
                  <Camera className="h-4 w-4 shrink-0 text-slate-700" />
                  <span>Stream Health</span>
                </CardTitle>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 shrink-0 px-2 text-xs"
                  onClick={streams.reconnect}
                  disabled={!streamsEnabled}
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Reconnect
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2.5">
                <div className="min-w-0 rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Preview FPS</p>
                  <p className="mt-0.5 font-semibold text-slate-900 tabular-nums">
                    {telemetry
                      ? `${telemetry.performance.preview_fps.toFixed(1)} (WS ${streams.clientPreviewFps.toFixed(1)})`
                      : `${streams.clientPreviewFps.toFixed(1)}`}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Monitoring Hz</p>
                  <p className="mt-0.5 font-semibold text-slate-900 tabular-nums">
                    {telemetry ? `${telemetry.performance.monitoring_hz.toFixed(2)} Hz` : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Facial Latency</p>
                  <p className="mt-0.5 font-semibold text-slate-900 tabular-nums">
                    {telemetry ? `${telemetry.performance.combined_inference_ms.toFixed(1)} ms` : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">YOLO Rate / Lat.</p>
                  <p className="mt-0.5 font-semibold text-slate-900 tabular-nums">
                    {telemetry
                      ? `${telemetry.performance.yolo_hz.toFixed(2)} Hz · ${telemetry.performance.yolo_ms.toFixed(1)} ms`
                      : '—'}
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
                <span>Telemetry WS: {formatLabel(streams.telemetryState)}</span>
                <span>Preview WS: {formatLabel(streams.previewState)}</span>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Right Hero Column: Compact Risk Score + Alerts */}
        <div className="min-w-0 space-y-4 lg:col-span-6">
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <div>
                  <CardTitle>Adaptive Risk Score</CardTitle>
                  <CardDescription>
                    Weighted fatigue (0.45), attention (0.35), &amp; phone activity (0.20)
                  </CardDescription>
                </div>
                {monitoringActive && risk?.trend && (
                  <Badge variant="neutral">Trend: {formatLabel(risk.trend)}</Badge>
                )}
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="grid items-center gap-4 sm:grid-cols-12">
                <div className="min-w-0 sm:col-span-5">
                  <RiskGauge
                    compact
                    score={monitoringActive ? (risk?.risk_score ?? null) : null}
                    level={monitoringActive ? (risk?.risk_level ?? null) : null}
                    availability={
                      monitoringActive ? (risk?.availability ?? 'unavailable') : 'standby'
                    }
                    isPartialScore={monitoringActive ? (risk?.is_partial_score ?? false) : false}
                    trend={monitoringActive ? (risk?.trend ?? 'stable') : 'unknown'}
                  />
                </div>

                {/* Severity-Colored Component Score Breakdown */}
                <div className="min-w-0 space-y-2.5 rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 text-xs sm:col-span-7">
                  {[
                    { label: 'Fatigue', val: monitoringActive ? (risk?.components.fatigue ?? null) : null },
                    { label: 'Attention', val: monitoringActive ? (risk?.components.attention ?? null) : null },
                    { label: 'Phone Activity', val: monitoringActive ? (risk?.components.phone_activity ?? null) : null },
                  ].map((comp) => (
                    <div key={comp.label} className="space-y-1">
                      <div className="flex justify-between text-slate-700">
                        <span>{comp.label}</span>
                        <span className="font-semibold tabular-nums">
                          {comp.val != null ? `${Math.round(comp.val)} / 100` : 'Unavailable'}
                        </span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${componentBarColor(comp.val)}`}
                          style={{
                            width: `${comp.val != null ? Math.min(100, Math.max(0, comp.val)) : 0}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {monitoringActive && (risk?.dominant_factors.length || risk?.applied_overrides.length) ? (
                <div className="flex flex-wrap gap-1.5">
                  {risk?.dominant_factors.map((f) => (
                    <Badge key={f} variant="moderate">
                      Factor: {formatLabel(f)}
                    </Badge>
                  ))}
                  {risk?.applied_overrides.map((o) => (
                    <Badge key={o} variant="high">
                      Override: {formatLabel(o)}
                    </Badge>
                  ))}
                </div>
              ) : null}

              <p className="text-[11px] leading-relaxed text-slate-500">
                Prototype monitoring heuristic only — not an accident probability, medical diagnosis,
                or fitness-to-drive certification.
              </p>
            </CardContent>
          </Card>

          {/* Intelligent Safety Alerts Panel */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center gap-2">
                  <Bell className="h-4 w-4 text-blue-600" />
                  Intelligent Safety Alerts
                </CardTitle>
                <Badge variant="neutral">
                  {monitoringActive ? (alertsState?.active_alerts.length ?? 0) : 0} Active
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-2.5">
              {primaryAlert ? (
                <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Badge variant={severityBadgeVariant(primaryAlert.severity)}>
                      {formatLabel(primaryAlert.severity)} · {formatLabel(primaryAlert.category)}
                    </Badge>
                    <span className="text-[11px] text-slate-500">
                      {formatLabel(primaryAlert.lifecycle_state)}
                      {telemetry
                        ? ` · Active ${formatDurationSec(Math.max(0, telemetry.timestamp_monotonic - primaryAlert.created_at))}`
                        : ''}
                    </span>
                  </div>
                  <p className="text-sm font-semibold text-slate-900">{primaryAlert.title}</p>
                  <p className="text-xs text-slate-700">{primaryAlert.message}</p>
                  {primaryAlert.recommendation && (
                    <p className="rounded-lg border border-slate-200 bg-white p-2 text-xs text-slate-600">
                      <strong>Guidance:</strong> {primaryAlert.recommendation}
                    </p>
                  )}
                  <div className="flex items-center justify-between pt-1">
                    <span className="text-[11px] text-slate-500">
                      Acknowledging does not clear risk or mark driver safe.
                    </span>
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={!monitoringActive || Boolean(primaryAlert.acknowledged_at)}
                      onClick={() => void handleAcknowledgeAlert()}
                    >
                      {primaryAlert.acknowledged_at ? 'Acknowledged' : 'Acknowledge'}
                    </Button>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-3.5 text-center text-xs text-slate-500">
                  {monitoringActive
                    ? 'No active safety warnings.'
                    : 'Alerts will appear here during an active monitoring session.'}
                </div>
              )}

              {secondaryAlerts.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-slate-600">Secondary Alerts</p>
                  {secondaryAlerts.map((alert) => (
                    <div
                      key={alert.alert_id}
                      className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs"
                    >
                      <span className="min-w-0 truncate font-medium text-slate-800">
                        {alert.title}
                        {telemetry && (
                          <span className="ml-1.5 font-normal text-slate-400">
                            ({formatDurationSec(Math.max(0, telemetry.timestamp_monotonic - alert.created_at))})
                          </span>
                        )}
                      </span>
                      <Badge variant={severityBadgeVariant(alert.severity)}>
                        {formatLabel(alert.severity)}
                      </Badge>
                    </div>
                  ))}
                </div>
              )}

              {alertsState?.rest_recommendation && (
                <div
                  className={`rounded-xl border p-3 text-xs ${
                    alertsState.rest_recommendation.state === 'reassessment_required'
                      ? 'border-amber-300 bg-amber-50 text-amber-950'
                      : alertsState.rest_recommendation.active
                        ? 'border-amber-200 bg-amber-50/70 text-amber-900'
                        : 'border-slate-200 bg-white text-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 font-semibold">
                      <Coffee className="h-4 w-4" />
                      Rest Guidance: {formatLabel(alertsState.rest_recommendation.state)}
                    </span>
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={
                        !monitoringActive ||
                        !alertsState.rest_recommendation.active ||
                        alertsState.rest_recommendation.state === 'rest_reported' ||
                        busyAction
                      }
                      onClick={() => void handleReportBreak()}
                    >
                      {alertsState.rest_recommendation.state === 'rest_reported'
                        ? 'Break Reported'
                        : 'Report Break'}
                    </Button>
                  </div>
                  <p className="mt-1">{alertsState.rest_recommendation.message}</p>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Detailed Telemetry Grid (Spacious 3-Column Layout) */}
      <div className="grid gap-4 md:grid-cols-3">
        {/* Fatigue Panel */}
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between gap-2">
              <CardTitle className="flex min-w-0 items-center gap-2 whitespace-nowrap text-sm">
                <Eye className="h-4 w-4 shrink-0 text-blue-600" />
                <span>Fatigue Metrics</span>
              </CardTitle>
              <Badge variant={fatigueBadgeVariant(fatigue?.state)} className="shrink-0 whitespace-nowrap">
                {fatigue ? formatLabel(fatigue.state) : 'Standby'}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">EAR / MAR</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {fatigue?.ear != null ? fatigue.ear.toFixed(3) : '—'} /{' '}
                  {fatigue?.mar != null ? fatigue.mar.toFixed(3) : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">PERCLOS</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {fatigue?.perclos != null ? `${(fatigue.perclos * 100).toFixed(1)}%` : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Blinks (Rate)</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {fatigue ? `${fatigue.blink_count} (${fatigue.blinks_per_min.toFixed(1)}/m)` : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Yawns / Closure</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {fatigue
                    ? `${fatigue.yawn_count} · ${fatigue.current_closure_sec.toFixed(1)}s`
                    : '—'}
                </p>
              </div>
            </div>
            <p className="text-slate-500">
              Eye state: <strong>{formatLabel(fatigue?.eye_state)}</strong> · Calibrated:{' '}
              <strong>{isFatigueCalibrated ? 'Yes' : 'No'}</strong>
            </p>
          </CardContent>
        </Card>

        {/* Attention Panel */}
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between gap-2">
              <CardTitle className="flex min-w-0 items-center gap-2 whitespace-nowrap text-sm">
                <Activity className="h-4 w-4 shrink-0 text-indigo-600" />
                <span>Attention &amp; Pose</span>
              </CardTitle>
              <Badge variant={attentionBadgeVariant(attention?.state)} className="shrink-0 whitespace-nowrap">
                {attention ? formatLabel(attention.state) : 'Standby'}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Direction</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {formatLabel(attention?.direction)}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Away / Absent</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {attention
                    ? `${attention.looking_away_sec.toFixed(1)}s / ${attention.absence_sec.toFixed(1)}s`
                    : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Rel. Yaw / Pitch</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {attention?.relative_pose
                    ? `${attention.relative_pose.yaw.toFixed(2)} / ${attention.relative_pose.pitch.toFixed(2)}`
                    : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Head Nods</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {attention ? attention.nod_count : '—'}
                </p>
              </div>
            </div>
            <p className="text-slate-500">
              Relative pose proxy (normalized) · Calibrated:{' '}
              <strong>{isAttentionCalibrated ? 'Yes' : 'No'}</strong>
            </p>
          </CardContent>
        </Card>

        {/* Phone Activity Panel */}
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between gap-2">
              <CardTitle className="flex min-w-0 items-center gap-2 whitespace-nowrap text-sm">
                <Smartphone className="h-4 w-4 shrink-0 text-violet-600" />
                <span>Phone Activity</span>
              </CardTitle>
              <Badge
                variant={phoneStateVariant(phoneActivity?.state ?? '')}
                className="shrink-0 whitespace-nowrap"
              >
                {phoneActivity ? formatLabel(phoneActivity.state) : 'Standby'}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">YOLO Detections</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {telemetry?.object_detection
                    ? `${telemetry.object_detection.phone_count} visible`
                    : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5">
                <p className="text-slate-500">Duration / Events</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {phoneActivity
                    ? `${phoneActivity.current_duration_sec.toFixed(1)}s (${phoneActivity.event_count})`
                    : '—'}
                </p>
              </div>
            </div>
            <p className="text-slate-600">
              Subtype: <strong>{formatLabel(phoneActivity?.subtype)}</strong>
            </p>
            <p className="text-[11px] text-slate-500">
              {phoneActivity?.state === 'phone_present'
                ? 'Visible phone only — presence alone is not unsafe usage.'
                : 'Proximity & temporal heuristic only; no hand-tracking verification.'}
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Active Incidents Strip when present */}
      {alertsState && alertsState.active_incidents.length > 0 && (
        <Card className="border-orange-200 bg-orange-50/40">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-orange-900">
              <ShieldAlert className="h-4 w-4 text-orange-600" />
              Active Incidents ({alertsState.active_incidents.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2.5 md:grid-cols-2">
            {alertsState.active_incidents.map((inc) => (
              <div
                key={inc.incident_id}
                className="flex items-center justify-between rounded-lg border border-orange-200 bg-white p-3 text-xs"
              >
                <div>
                  <p className="font-semibold text-slate-900">{formatLabel(inc.category)}</p>
                  <p className="text-slate-500">
                    Duration: {inc.duration_sec.toFixed(1)}s · Peak Risk:{' '}
                    {inc.peak_risk_score != null ? inc.peak_risk_score.toFixed(1) : '—'}
                  </p>
                </div>
                <Badge variant={severityBadgeVariant(inc.max_severity)}>
                  {formatLabel(inc.max_severity)}
                </Badge>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      {drivers.length > 0 && enrolledDrivers.length === 0 && !monitoringActive && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>
            No enrolled biometric driver template found yet. Visit Driver Profiles to enroll a face
            before starting live monitoring.
          </span>
        </div>
      )}
    </div>
  )
}
