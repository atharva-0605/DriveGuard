import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowRight,
  Camera,
  CheckCircle2,
  Compass,
  Eye,
  Info,
  Loader2,
  ShieldCheck,
  SlidersHorizontal,
  Timer,
  Video,
  XCircle,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { driversApi } from '@/api/endpoints'
import { PageHeader } from '@/components/common/PageHeader'
import { CameraPreviewCanvas } from '@/components/monitoring/CameraPreviewCanvas'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/input'
import { useToast } from '@/components/ui/toast'
import { useMonitoringStreams } from '@/hooks/useMonitoringStreams'
import { formatLabel } from '@/lib/utils'
import type { BiometricAuthStatusResponse, CalibrationStatusResponse } from '@/types/api'

type ActiveWorkflow = 'fatigue' | 'attention' | 'liveness' | null

function formatChallengePrompt(challenge: string | null | undefined): string {
  if (!challenge) return 'Hold natural gaze toward the camera'
  const c = challenge.toLowerCase()
  if (c.includes('blink')) return 'Blink naturally toward the camera'
  if (c.includes('left')) return 'Turn your head slightly left, then return forward'
  if (c.includes('right')) return 'Turn your head slightly right, then return forward'
  return formatLabel(challenge)
}

export function CalibrationPage() {
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const drivers = driversQuery.data ?? []
  const [selectedDriverId, setSelectedDriverId] = useState<string>('')
  const [activeWorkflow, setActiveWorkflow] = useState<ActiveWorkflow>(null)
  const [liveCalState, setLiveCalState] = useState<Partial<CalibrationStatusResponse> | null>(null)
  const [liveAuthState, setLiveAuthState] = useState<BiometricAuthStatusResponse | null>(null)
  const [actionBusy, setActionBusy] = useState(false)

  const effectiveDriverId = selectedDriverId || drivers[0]?.driver_identifier || ''
  const selectedDriver = drivers.find((d) => d.driver_identifier === effectiveDriverId) ?? null

  const calStatusQuery = useQuery({
    queryKey: ['calibration', effectiveDriverId],
    queryFn: () => driversApi.getCalibrationStatus(effectiveDriverId),
    enabled: Boolean(effectiveDriverId),
  })

  const streams = useMonitoringStreams(activeWorkflow !== null, {
    onCalibration: (evt) => {
      if (evt.driver_id !== effectiveDriverId) return
      setLiveCalState({
        active_calibration: evt.kind,
        sample_count: evt.sample_count,
        target_samples: evt.target_samples,
        valid_duration_sec: evt.valid_duration_sec,
        target_duration_sec: evt.target_duration_sec,
        completed: evt.completed,
        failed: evt.failed,
        message: evt.message,
      })

      if (evt.completed || evt.failed) {
        setActiveWorkflow(null)
        queryClient.invalidateQueries({ queryKey: ['calibration', effectiveDriverId] })
        queryClient.invalidateQueries({ queryKey: ['drivers'] })
        pushToast({
          title: evt.completed
            ? `${formatLabel(evt.kind)} calibration complete`
            : `${formatLabel(evt.kind)} calibration failed`,
          description: evt.message,
          tone: evt.completed ? 'success' : 'error',
        })
      }
    },
    onBiometricAuth: (evt) => {
      if (activeWorkflow !== 'liveness') return
      if (evt.driver_id && evt.driver_id !== effectiveDriverId) return

      setLiveAuthState((prev) => ({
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

      const terminalStates = ['authenticated', 'unknown_driver', 'authentication_failed', 'timeout']
      if (terminalStates.includes(evt.state.toLowerCase())) {
        setActiveWorkflow(null)
        pushToast({
          title: evt.authenticated ? 'Biometric + Liveness Passed' : 'Biometric Check Ended',
          description: evt.message,
          tone: evt.authenticated ? 'success' : 'warning',
        })
      }
    },
  })

  // Poll REST status as fallback during active calibration or liveness check
  useEffect(() => {
    if (!effectiveDriverId || !activeWorkflow) return
    const timer = window.setInterval(async () => {
      try {
        if (activeWorkflow === 'liveness') {
          const auth = await driversApi.getBiometricAuthStatus(effectiveDriverId)
          setLiveAuthState(auth)
          const terminal = ['authenticated', 'unknown_driver', 'authentication_failed', 'timeout']
          if (terminal.includes(auth.state.toLowerCase()) || auth.runtime_mode === 'idle') {
            setActiveWorkflow(null)
          }
        } else {
          const cal = await driversApi.getCalibrationStatus(effectiveDriverId)
          setLiveCalState(cal)
          if (cal.completed || cal.failed || cal.active_calibration === null) {
            setActiveWorkflow(null)
            queryClient.invalidateQueries({ queryKey: ['calibration', effectiveDriverId] })
            queryClient.invalidateQueries({ queryKey: ['drivers'] })
          }
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 900)
    return () => window.clearInterval(timer)
  }, [effectiveDriverId, activeWorkflow, queryClient])

  const startWorkflow = async (kind: ActiveWorkflow) => {
    if (!effectiveDriverId || !kind) return
    streams.clearWorkflowEvents()
    setActionBusy(true)
    setLiveCalState(null)
    setLiveAuthState(null)
    try {
      if (kind === 'fatigue') {
        await driversApi.startFatigueCalibration(effectiveDriverId)
      } else if (kind === 'attention') {
        await driversApi.startAttentionCalibration(effectiveDriverId)
      } else {
        await driversApi.startBiometricAuth(effectiveDriverId)
      }
      setActiveWorkflow(kind)
    } catch (err) {
      pushToast({
        title: 'Unable to start workflow',
        description: err instanceof ApiError ? err.message : 'Backend rejected request.',
        tone: 'error',
      })
    } finally {
      setActionBusy(false)
    }
  }

  const cancelActiveWorkflow = async () => {
    if (!effectiveDriverId || !activeWorkflow) return
    setActionBusy(true)
    try {
      if (activeWorkflow === 'liveness') {
        await driversApi.cancelBiometricAuth(effectiveDriverId)
      } else {
        await driversApi.cancelCalibration(effectiveDriverId)
      }
    } catch {
      // Safe reset
    } finally {
      setActiveWorkflow(null)
      setActionBusy(false)
    }
  }

  const calStatus = calStatusQuery.data
  const fatigueCalibrated =
    calStatus?.fatigue_calibrated ?? selectedDriver?.local_fatigue_calibrated ?? false
  const attentionCalibrated =
    calStatus?.attention_calibrated ?? selectedDriver?.local_attention_calibrated ?? false

  const activeSampleCount = liveCalState?.sample_count ?? calStatus?.sample_count ?? 0
  const activeTargetSamples = liveCalState?.target_samples ?? calStatus?.target_samples ?? 0
  const calProgressPct =
    activeTargetSamples > 0
      ? Math.min(100, Math.round((activeSampleCount / activeTargetSamples) * 100))
      : 0

  const authTerminalFailure =
    liveAuthState &&
    !liveAuthState.authenticated &&
    ['unknown_driver', 'authentication_failed', 'timeout'].includes(
      liveAuthState.state.toLowerCase(),
    )

  return (
    <div className="space-y-5">
      <PageHeader
        title="Baseline Calibration & Liveness Test"
        description="Record personalized open-eye, resting-mouth, and neutral head-pose baselines or test biometric verification."
        actions={
          <div className="flex items-center gap-2">
            <label htmlFor="cal-driver-select" className="text-xs font-medium text-slate-600">
              Driver:
            </label>
            <select
              id="cal-driver-select"
              value={effectiveDriverId}
              disabled={activeWorkflow !== null || drivers.length === 0}
              onChange={(e) => {
                setSelectedDriverId(e.target.value)
                setLiveCalState(null)
                setLiveAuthState(null)
              }}
              className="h-9 w-full min-w-0 rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 sm:w-auto sm:max-w-[290px]"
            >
              {drivers.length === 0 ? (
                <option value="">No drivers available</option>
              ) : (
                drivers.map((d) => (
                  <option key={d.driver_identifier} value={d.driver_identifier}>
                    {d.display_name} ({d.driver_identifier})
                  </option>
                ))
              )}
            </select>
          </div>
        }
      />

      {/* Action Cards + Persisted Baseline Status */}
      <div className="grid gap-4 md:grid-cols-3">
        <Card className="flex flex-col justify-between">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
                <Eye className="h-4 w-4" />
              </div>
              {calStatusQuery.isLoading ? (
                <Skeleton className="h-5 w-20" />
              ) : (
                <Badge variant={fatigueCalibrated ? 'low' : 'neutral'}>
                  {fatigueCalibrated ? 'Baseline Saved' : 'Uncalibrated'}
                </Badge>
              )}
            </div>
            <CardTitle className="mt-2">Fatigue Baseline</CardTitle>
            <CardDescription>
              Collects ~10–15s of natural stationary eye &amp; mouth geometry (median EAR &amp; MAR).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button
              variant={fatigueCalibrated ? 'outline' : 'brand'}
              size="sm"
              className="w-full"
              disabled={!effectiveDriverId || activeWorkflow !== null || actionBusy}
              onClick={() => void startWorkflow('fatigue')}
            >
              <SlidersHorizontal className="h-4 w-4" />
              {fatigueCalibrated ? 'Recalibrate Fatigue' : 'Start Fatigue Calibration'}
            </Button>
          </CardContent>
        </Card>

        <Card className="flex flex-col justify-between">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
                <Compass className="h-4 w-4" />
              </div>
              {calStatusQuery.isLoading ? (
                <Skeleton className="h-5 w-20" />
              ) : (
                <Badge variant={attentionCalibrated ? 'low' : 'neutral'}>
                  {attentionCalibrated ? 'Baseline Saved' : 'Uncalibrated'}
                </Badge>
              )}
            </div>
            <CardTitle className="mt-2">Neutral Head Pose</CardTitle>
            <CardDescription>
              Collects ~5–10s of forward-facing yaw, pitch, and roll baselines relative to camera.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button
              variant={attentionCalibrated ? 'outline' : 'brand'}
              size="sm"
              className="w-full"
              disabled={!effectiveDriverId || activeWorkflow !== null || actionBusy}
              onClick={() => void startWorkflow('attention')}
            >
              <Compass className="h-4 w-4" />
              {attentionCalibrated ? 'Recalibrate Attention' : 'Start Attention Calibration'}
            </Button>
          </CardContent>
        </Card>

        <Card className="flex flex-col justify-between">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-50 text-emerald-700">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <Badge variant="primary">Interactive Check</Badge>
            </div>
            <CardTitle className="mt-2">Biometric + Liveness Check</CardTitle>
            <CardDescription>
              Verifies facial identity plus a randomized 2-step blink / head-turn liveness test.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button
              variant="outline"
              size="sm"
              className="w-full"
              disabled={!effectiveDriverId || activeWorkflow !== null || actionBusy}
              onClick={() => void startWorkflow('liveness')}
            >
              <Camera className="h-4 w-4" />
              Test Face + Liveness
            </Button>
          </CardContent>
        </Card>
      </div>

      {/* Compact Laptop-Friendly Camera & Live Workflow Split */}
      <div className="grid items-start gap-5 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-6">
          <CameraPreviewCanvas
            bindPreviewImage={streams.bindPreviewImage}
            hasPreviewFrame={streams.hasPreviewFrame}
            previewState={streams.previewState}
            previewFps={streams.clientPreviewFps}
            cameraError={streams.cameraError}
            workflowActive={activeWorkflow !== null}
            aspectClassName="aspect-[4/3] max-h-[340px] w-full"
            idleTitle="Calibration & Liveness Camera Idle"
            idleDescription="Select Fatigue Baseline, Neutral Head Pose, or Biometric Check above to start the shared camera feed."
          />
        </div>

        <Card className="min-w-0 lg:col-span-6">
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Live Workflow Status</CardTitle>
              {activeWorkflow ? (
                <Badge variant="primary" className="shrink-0 whitespace-nowrap">
                  {formatLabel(activeWorkflow)} Active
                </Badge>
              ) : (
                <Badge variant="neutral" className="shrink-0 whitespace-nowrap">
                  Camera Idle
                </Badge>
              )}
            </div>
            <CardDescription>
              Keep your face centered in even lighting while looking forward naturally.
            </CardDescription>
          </CardHeader>

          <CardContent className="space-y-4">
            {/* Active or Recent Biometric / Liveness Challenge UI */}
            {(activeWorkflow === 'liveness' || liveAuthState) && activeWorkflow !== 'fatigue' && activeWorkflow !== 'attention' && (
              <>
                {liveAuthState?.authenticated ? (
                  <div className="space-y-3 rounded-xl border border-emerald-200 bg-emerald-50/70 p-4 text-xs text-emerald-900">
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-start gap-2.5">
                        <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
                        <div>
                          <p className="text-sm font-semibold">Biometric + Liveness Verified</p>
                          <p className="mt-0.5 text-emerald-800">{liveAuthState.message}</p>
                        </div>
                      </div>
                      {liveAuthState.similarity != null && (
                        <Badge variant="low">
                          Match {(liveAuthState.similarity * 100).toFixed(0)}%
                        </Badge>
                      )}
                    </div>
                    <Button variant="brand" size="sm" asChild>
                      <Link to="/monitoring">
                        <Video className="h-3.5 w-3.5" />
                        Proceed to Live Monitoring
                        <ArrowRight className="h-3.5 w-3.5" />
                      </Link>
                    </Button>
                  </div>
                ) : authTerminalFailure ? (
                  <div className="space-y-3 rounded-xl border border-red-200 bg-red-50/80 p-4 text-xs text-red-900">
                    <div className="flex items-start gap-2.5">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                      <div>
                        <p className="font-semibold">
                          Verification Failed ({formatLabel(liveAuthState.state)})
                        </p>
                        <p className="mt-0.5 text-red-800">{liveAuthState.message}</p>
                        <p className="mt-1.5 text-[11px] text-red-700">
                          Ensure single-face visibility, balanced front lighting, and steady movement
                          before retrying.
                        </p>
                      </div>
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => void startWorkflow('liveness')}
                    >
                      Retry Biometric Check
                    </Button>
                  </div>
                ) : liveAuthState ? (
                  <div className="space-y-3 rounded-xl border border-blue-200 bg-blue-50/60 p-4 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900">
                        {formatLabel(liveAuthState.state)}
                        {liveAuthState.challenge_index != null && liveAuthState.total_challenges != null
                          ? ` · Step ${liveAuthState.challenge_index + 1} of ${liveAuthState.total_challenges}`
                          : ''}
                      </span>
                      {liveAuthState.remaining_sec != null && (
                        <Badge variant="moderate" className="font-mono">
                          <Timer className="h-3 w-3" />
                          {liveAuthState.remaining_sec.toFixed(1)}s left
                        </Badge>
                      )}
                    </div>
                    <div className="rounded-lg border border-blue-200/80 bg-white p-3">
                      <p className="text-[11px] font-semibold uppercase tracking-wide text-blue-600">
                        Active Prompt
                      </p>
                      <p className="mt-1 text-sm font-semibold text-slate-900">
                        {formatChallengePrompt(liveAuthState.challenge)}
                      </p>
                    </div>
                    <div className="flex items-center justify-between text-slate-600">
                      <span>{liveAuthState.message}</span>
                      {liveAuthState.similarity != null && (
                        <span className="font-mono font-medium">
                          Similarity: {liveAuthState.similarity.toFixed(3)}
                        </span>
                      )}
                    </div>
                  </div>
                ) : null}
              </>
            )}

            {/* Calibration Progress & Results */}
            {(activeWorkflow === 'fatigue' || activeWorkflow === 'attention' || liveCalState) &&
              activeWorkflow !== 'liveness' && (
                <div
                  className={
                    liveCalState?.completed
                      ? 'space-y-3 rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 text-xs'
                      : liveCalState?.failed
                        ? 'space-y-3 rounded-xl border border-red-200 bg-red-50/70 p-4 text-xs'
                        : 'space-y-3 rounded-xl border border-slate-200 bg-slate-50/80 p-4 text-xs'
                  }
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">
                      {activeSampleCount} valid samples collected
                      {activeTargetSamples > 0 ? ` — minimum required: ${activeTargetSamples}` : ''}
                    </span>
                    <span className="font-mono text-slate-600">
                      {(liveCalState?.valid_duration_sec ?? 0).toFixed(1)}s /{' '}
                      {(liveCalState?.target_duration_sec ?? 0).toFixed(1)}s
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-200">
                    <div
                      className={
                        liveCalState?.completed
                          ? 'h-full rounded-full bg-emerald-600 transition-all duration-300'
                          : liveCalState?.failed
                            ? 'h-full rounded-full bg-red-500 transition-all duration-300'
                            : 'h-full rounded-full bg-blue-600 transition-all duration-300'
                      }
                      style={{ width: `${calProgressPct}%` }}
                    />
                  </div>
                  <p className="text-slate-700">
                    {liveCalState?.message ?? 'Look naturally toward the camera without rapid movement.'}
                  </p>
                  {liveCalState?.completed && (
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-800">
                        <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                        Baseline saved for {selectedDriver?.display_name ?? effectiveDriverId}
                      </span>
                      <Button variant="brand" size="sm" asChild>
                        <Link to="/monitoring">
                          Go to Live Monitoring
                          <ArrowRight className="h-3.5 w-3.5" />
                        </Link>
                      </Button>
                    </div>
                  )}
                </div>
              )}

            {/* Persisted Calibration Summary when Idle */}
            {!activeWorkflow && (
              <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
                <div className="min-w-0 rounded-xl border border-slate-200/80 bg-slate-50/60 p-3">
                  <p className="text-slate-500">Persisted Fatigue Profile</p>
                  <p className="mt-1 font-semibold text-slate-900">
                    {fatigueCalibrated ? 'Calibrated & Active' : 'Not Yet Calibrated'}
                  </p>
                </div>
                <div className="min-w-0 rounded-xl border border-slate-200/80 bg-slate-50/60 p-3">
                  <p className="text-slate-500">Persisted Attention Profile</p>
                  <p className="mt-1 font-semibold text-slate-900">
                    {attentionCalibrated ? 'Calibrated & Active' : 'Not Yet Calibrated'}
                  </p>
                </div>
              </div>
            )}

            {activeWorkflow && (
              <Button
                variant="outline"
                className="w-full"
                disabled={actionBusy}
                onClick={() => void cancelActiveWorkflow()}
              >
                {actionBusy ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <XCircle className="h-4 w-4" />
                )}
                Cancel Active Workflow
              </Button>
            )}

            <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs leading-relaxed text-slate-600">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
              <span>
                Persisted baseline status reflects saved calibration files, separate from live
                camera tracking state. Calibration does not adapt during fatigue and does not
                certify fitness to drive.
              </span>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
