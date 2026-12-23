import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Compass,
  Gamepad2,
  Home,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
  Trophy,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { driversApi, gamesApi, monitoringApi } from '@/api/endpoints'
import { CameraPreviewCanvas } from '@/components/monitoring/CameraPreviewCanvas'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { useToast } from '@/components/ui/toast'
import { useMonitoringStreams } from '@/hooks/useMonitoringStreams'
import {
  applyHeadDirection,
  createInitialSnakeState,
  DEFAULT_SNAKE_TARGET_SCORE,
  stepSnakeState,
  type SnakeGameState,
  type SnakeMoveDir,
} from '@/lib/snakeGame'
import { formatDateTime, formatLabel } from '@/lib/utils'
import type { SnakeGameActivityResponse } from '@/types/api'

const GAME_TICK_MS = 230

function DirectionBadge({ direction }: { direction: string }) {
  const dir = direction.toUpperCase()
  if (dir === 'LEFT') {
    return (
      <Badge variant="primary" className="gap-1">
        <ArrowLeft className="h-3.5 w-3.5" /> LEFT
      </Badge>
    )
  }
  if (dir === 'RIGHT') {
    return (
      <Badge variant="primary" className="gap-1">
        <ArrowRight className="h-3.5 w-3.5" /> RIGHT
      </Badge>
    )
  }
  if (dir === 'UP') {
    return (
      <Badge variant="primary" className="gap-1">
        <ArrowUp className="h-3.5 w-3.5" /> UP
      </Badge>
    )
  }
  if (dir === 'DOWN') {
    return (
      <Badge variant="primary" className="gap-1">
        <ArrowDown className="h-3.5 w-3.5" /> DOWN
      </Badge>
    )
  }
  if (dir === 'NEUTRAL') {
    return (
      <Badge variant="low" className="gap-1">
        <Compass className="h-3.5 w-3.5" /> NEUTRAL
      </Badge>
    )
  }
  return <Badge variant="neutral">UNAVAILABLE</Badge>
}

function HeadDirectionPad({ direction }: { direction: string }) {
  const dir = direction.toUpperCase()
  const cellClass = (target: string) =>
    dir === target
      ? target === 'NEUTRAL'
        ? 'border-emerald-400 bg-emerald-50 text-emerald-700 shadow-xs ring-2 ring-emerald-500/20'
        : 'border-blue-500 bg-blue-50 text-blue-700 shadow-xs ring-2 ring-blue-500/20'
      : 'border-slate-200 bg-slate-50/70 text-slate-400'

  return (
    <div
      className="mx-auto grid w-52 grid-cols-3 grid-rows-3 gap-2 text-[10px] font-semibold"
      aria-label="Head direction indicator pad"
    >
      <div aria-hidden="true" />
      <div className={`flex min-h-[44px] flex-col items-center justify-center rounded-lg border transition-colors ${cellClass('UP')}`}>
        <ArrowUp className="h-3.5 w-3.5 shrink-0" />
        <span>UP</span>
      </div>
      <div aria-hidden="true" />

      <div className={`flex min-h-[44px] flex-col items-center justify-center rounded-lg border transition-colors ${cellClass('LEFT')}`}>
        <ArrowLeft className="h-3.5 w-3.5 shrink-0" />
        <span>LEFT</span>
      </div>
      <div className={`flex min-h-[44px] flex-col items-center justify-center rounded-lg border transition-colors ${cellClass('NEUTRAL')}`}>
        <Compass className="h-3.5 w-3.5 shrink-0" />
        <span>HOLD</span>
      </div>
      <div className={`flex min-h-[44px] flex-col items-center justify-center rounded-lg border transition-colors ${cellClass('RIGHT')}`}>
        <ArrowRight className="h-3.5 w-3.5 shrink-0" />
        <span>RIGHT</span>
      </div>

      <div aria-hidden="true" />
      <div className={`flex min-h-[44px] flex-col items-center justify-center rounded-lg border transition-colors ${cellClass('DOWN')}`}>
        <ArrowDown className="h-3.5 w-3.5 shrink-0" />
        <span>DOWN</span>
      </div>
      <div aria-hidden="true" />
    </div>
  )
}

export function SnakeGamePage() {
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const { pushToast } = useToast()

  const queryDriver = searchParams.get('driver') ?? ''
  const querySession = searchParams.get('session') ?? ''
  const queryActivity = searchParams.get('activity') ?? ''
  const fromIntervention = searchParams.get('fromIntervention') === '1'

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const monitoringStatusQuery = useQuery({
    queryKey: ['monitoring', 'status'],
    queryFn: () => monitoringApi.status(),
    refetchInterval: 4000,
  })

  const historyQuery = useQuery({
    queryKey: ['games', 'snake', 'history'],
    queryFn: () => gamesApi.snakeHistory({ limit: 10 }),
  })

  const drivers = driversQuery.data ?? []
  const monitoringActive = Boolean(monitoringStatusQuery.data?.active)

  const [selectedDriverId, setSelectedDriverId] = useState(queryDriver)
  const effectiveDriverId =
    selectedDriverId || drivers[0]?.driver_identifier || ''

  const [parkedConfirmed, setParkedConfirmed] = useState(false)
  const [activeActivityId, setActiveActivityId] = useState<string | null>(null)
  const [gameState, setGameState] = useState<SnakeGameState>(() =>
    createInitialSnakeState(),
  )
  const [pauseReason, setPauseReason] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [finishedRecord, setFinishedRecord] =
    useState<SnakeGameActivityResponse | null>(null)

  const activeActivityIdRef = useRef<string | null>(null)
  const finalizedIdsRef = useRef<Set<string>>(new Set())
  const gameScoreRef = useRef(0)

  useEffect(() => {
    activeActivityIdRef.current = activeActivityId
  }, [activeActivityId])

  useEffect(() => {
    gameScoreRef.current = gameState.score
  }, [gameState.score])

  // Adopt already-active backend Snake activity (e.g., launched automatically after parked intervention).
  useEffect(() => {
    let cancelled = false
    if (activeActivityIdRef.current) return
    void gamesApi
      .snakeStatus()
      .then((status) => {
        if (cancelled || !status.active || !status.activity_id) return
        if (finalizedIdsRef.current.has(status.activity_id)) return
        if (queryActivity && status.activity_id !== queryActivity) return
        if (status.driver_identifier) {
          setSelectedDriverId(status.driver_identifier)
        }
        setParkedConfirmed(true)
        setFinishedRecord(null)
        setPauseReason(null)
        setGameState({
          ...createInitialSnakeState(undefined, DEFAULT_SNAKE_TARGET_SCORE),
          status: 'playing',
        })
        setActiveActivityId(status.activity_id)
      })
      .catch(() => {
        // Safe fallback to standby controls if status lookup fails
      })
    return () => {
      cancelled = true
    }
  }, [queryActivity])

  const streamsEnabled = Boolean(activeActivityId)
  const streams = useMonitoringStreams(streamsEnabled, {
    onSnakePose: (pose) => {
      if (pose.activity_id !== activeActivityIdRef.current) return
      if (!pose.tracking_valid) {
        setGameState((prev) =>
          prev.status === 'playing' ? { ...prev, status: 'paused' } : prev,
        )
        setPauseReason(pose.message || 'Face tracking unavailable — resume when visible.')
        return
      }
      if (!pose.neutral_initialized) {
        return
      }
      if (
        pose.direction === 'LEFT' ||
        pose.direction === 'RIGHT' ||
        pose.direction === 'UP' ||
        pose.direction === 'DOWN'
      ) {
        setGameState((prev) => applyHeadDirection(prev, pose.direction as SnakeMoveDir))
      }
    },
  })

  const pose = streams.snakePoseEvent
  const trackingReady = Boolean(pose?.tracking_valid && pose?.neutral_initialized)

  const finalizeBackendGame = useCallback(
    async (
      activityId: string,
      score: number,
      completionStatus: 'completed' | 'cancelled' | 'abandoned',
    ) => {
      if (finalizedIdsRef.current.has(activityId)) return null
      finalizedIdsRef.current.add(activityId)
      try {
        const res = await gamesApi.finishSnake(activityId, {
          score,
          completion_status: completionStatus,
        })
        setActiveActivityId(null)
        setFinishedRecord(res)
        queryClient.invalidateQueries({ queryKey: ['games', 'snake', 'history'] })
        queryClient.invalidateQueries({ queryKey: ['monitoring', 'status'] })
        return res
      } catch (err) {
        finalizedIdsRef.current.delete(activityId)
        throw err
      }
    },
    [queryClient],
  )

  // Auto-pause if WebSocket telemetry goes stale or camera disconnects during play.
  useEffect(() => {
    if (!activeActivityId || gameState.status !== 'playing') return
    if (!streams.cameraError && !streams.isStale) return
    const timer = window.setTimeout(() => {
      setGameState((prev) =>
        prev.status === 'playing' ? { ...prev, status: 'paused' } : prev,
      )
      setPauseReason(
        streams.cameraError ||
          'Head-pose telemetry stalled — reconnect camera/face view before resuming.',
      )
    }, 0)
    return () => window.clearTimeout(timer)
  }, [activeActivityId, gameState.status, streams.cameraError, streams.isStale])

  // Independent fixed-interval Snake movement loop (decoupled from camera & inference FPS).
  useEffect(() => {
    if (!activeActivityId || gameState.status !== 'playing') return
    if (!trackingReady) return

    const timer = window.setInterval(() => {
      setGameState((prev) => stepSnakeState(prev))
    }, GAME_TICK_MS)

    return () => window.clearInterval(timer)
  }, [activeActivityId, gameState.status, trackingReady])

  // Persist completion cleanly as soon as target score (10/10) is reached.
  useEffect(() => {
    if (
      activeActivityId &&
      gameState.status === 'completed' &&
      !finalizedIdsRef.current.has(activeActivityId)
    ) {
      void finalizeBackendGame(activeActivityId, gameState.score, 'completed').then((res) => {
        if (res) {
          pushToast({
            title: `Snake challenge complete (${res.score}/${res.target_score})`,
            description:
              'Rest-break activity saved. Note: this does not certify alertness or fitness to drive.',
            tone: 'success',
          })
        }
      })
    }
  }, [activeActivityId, gameState.status, gameState.score, finalizeBackendGame, pushToast])

  // Cleanup camera & unclosed activity if the user navigates away cleanly.
  useEffect(() => {
    const finalizedSet = finalizedIdsRef.current
    return () => {
      const pendingId = activeActivityIdRef.current
      if (pendingId && !finalizedSet.has(pendingId)) {
        finalizedSet.add(pendingId)
        void gamesApi
          .finishSnake(pendingId, {
            score: Math.min(DEFAULT_SNAKE_TARGET_SCORE, Math.max(0, gameScoreRef.current)),
            completion_status: 'abandoned',
          })
          .catch(() => {})
      }
    }
  }, [])

  const handleStartChallenge = async () => {
    if (!effectiveDriverId || !parkedConfirmed || monitoringActive) return
    streams.clearWorkflowEvents()
    setBusy(true)
    setFinishedRecord(null)
    setPauseReason(null)
    try {
      const started = await gamesApi.startSnake({
        driver_identifier: effectiveDriverId,
        parked_confirmed: true,
        related_session_id: querySession || null,
      })
      const freshBoard = createInitialSnakeState()
      setGameState({ ...freshBoard, status: 'playing' })
      setActiveActivityId(started.id)
      pushToast({
        title: 'Snake break challenge started',
        description: 'Move your head gently left, right, up, or down to steer.',
        tone: 'info',
      })
    } catch (err) {
      pushToast({
        title: 'Cannot start Snake challenge',
        description:
          err instanceof ApiError ? err.message : 'Ensure monitoring is stopped and camera is free.',
        tone: 'error',
      })
    } finally {
      setBusy(false)
    }
  }

  const handlePause = () => {
    if (gameState.status !== 'playing') return
    setGameState((prev) => ({ ...prev, status: 'paused' }))
    setPauseReason('Game paused by user.')
  }

  const handleResume = () => {
    if (gameState.status !== 'paused') return
    if (!trackingReady) {
      pushToast({
        title: 'Face tracking required',
        description: 'Center a single face in the camera preview before resuming.',
        tone: 'warning',
      })
      return
    }
    setPauseReason(null)
    setGameState((prev) => ({ ...prev, status: 'playing' }))
  }

  const handleRestart = async () => {
    if (busy) return
    if (activeActivityId && !finalizedIdsRef.current.has(activeActivityId)) {
      setBusy(true)
      try {
        await finalizeBackendGame(activeActivityId, gameState.score, 'cancelled')
      } catch {
        // Proceed to fresh restart cleanly
      } finally {
        setBusy(false)
      }
    }
    await handleStartChallenge()
  }

  const handleExit = async () => {
    if (activeActivityId && !finalizedIdsRef.current.has(activeActivityId)) {
      setBusy(true)
      try {
        await finalizeBackendGame(activeActivityId, gameState.score, 'cancelled')
        pushToast({
          title: 'Snake challenge exited',
          description: 'Shared camera released and activity saved.',
          tone: 'info',
        })
      } catch (err) {
        pushToast({
          title: 'Exit warning',
          description: err instanceof ApiError ? err.message : 'Unable to finalize game.',
          tone: 'warning',
        })
      } finally {
        setBusy(false)
      }
    }
    setActiveActivityId(null)
    setPauseReason(null)
    setGameState(createInitialSnakeState())
  }

  const progressPct = Math.min(
    100,
    Math.round((gameState.score / gameState.targetScore) * 100),
  )

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <Card>
        <CardContent className="flex flex-col gap-4 p-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Gamepad2 className="h-5 w-5 text-blue-600" />
              <h2 className="text-lg font-bold text-slate-900">DriveGuard Snake Challenge</h2>
              <Badge variant="primary">Parked Rest-Break Activity</Badge>
              {activeActivityId ? (
                <Badge variant={gameState.status === 'playing' ? 'low' : 'moderate'}>
                  {formatLabel(gameState.status)}
                </Badge>
              ) : (
                <Badge variant="neutral">Standby</Badge>
              )}
            </div>
            <p className="text-xs text-slate-600">
              Optional {DEFAULT_SNAKE_TARGET_SCORE}-point head-controlled Snake mini-game during a
              parked rest break. Uses MediaPipe relative head orientation; does not clear fatigue
              incidents or certify fitness to drive.
            </p>
          </div>

          <Button variant="outline" size="sm" onClick={() => void navigate('/dashboard')}>
            <Home className="h-4 w-4" />
            Return to Dashboard
          </Button>
        </CardContent>
      </Card>

      {fromIntervention && activeActivityId && (
        <div className="flex flex-col gap-2 rounded-xl border border-blue-200 bg-blue-50/70 p-3.5 text-xs text-blue-950 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="font-semibold">
              Launched from Rest-Break Intervention
              {querySession ? ` (Session ${querySession})` : ''}
            </p>
            <p className="mt-0.5 text-blue-900/90">
              Previous monitoring session was stopped and persisted cleanly. You may exit anytime to
              take physical rest; completing the challenge never auto-resumes monitoring.
            </p>
          </div>
          <Button size="sm" variant="outline" className="shrink-0 bg-white" onClick={() => void handleExit()}>
            Exit &amp; Take Rest
          </Button>
        </div>
      )}

      {/* Active Driving Monitoring Safety Lock */}
      {monitoringActive && (
        <div className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-xs text-red-900 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-2.5">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div>
              <p className="font-semibold">Live Driving Monitoring Is Active</p>
              <p className="mt-0.5">
                Stop your driving monitoring session and park safely before launching the Snake
                rest-break challenge. Safety monitoring is never disabled for gameplay.
              </p>
            </div>
          </div>
          <Button variant="outline" size="sm" asChild className="shrink-0 bg-white">
            <Link to="/monitoring">Go to Live Monitoring</Link>
          </Button>
        </div>
      )}

      {/* Parked Safety Confirmation & Setup Bar (when idle / finished) */}
      {!activeActivityId && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Parked Vehicle Confirmation &amp; Controls</CardTitle>
            <CardDescription>
              Turn head left/right or gently tilt up/down to steer. Neutral posture keeps the snake
              moving straight. Boundaries wrap around. Target: {DEFAULT_SNAKE_TARGET_SCORE} apples.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <label className="text-xs font-medium text-slate-700" htmlFor="snake-driver-select">
                Driver Profile:
              </label>
              <select
                id="snake-driver-select"
                value={effectiveDriverId}
                onChange={(e) => setSelectedDriverId(e.target.value)}
                disabled={drivers.length === 0 || monitoringActive}
                className="h-9 w-full min-w-0 rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800 sm:w-auto sm:max-w-[300px]"
              >
                {drivers.length === 0 ? (
                  <option value="">No registered drivers</option>
                ) : (
                  drivers.map((d) => (
                    <option key={d.driver_identifier} value={d.driver_identifier}>
                      {d.display_name} ({d.driver_identifier})
                    </option>
                  ))
                )}
              </select>
            </div>

            <label className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/60 p-3.5 text-xs text-amber-950">
              <input
                type="checkbox"
                checked={parkedConfirmed}
                onChange={(e) => setParkedConfirmed(e.target.checked)}
                disabled={monitoringActive}
                className="mt-0.5 h-4 w-4 rounded border-amber-400 text-blue-600 focus:ring-blue-600"
              />
              <span>
                <strong>Parked Confirmation (Required):</strong> I confirm that the vehicle is
                safely stopped and parked in a safe location.{' '}
                <span className="text-amber-800">
                  (User-confirmed status only — the system cannot independently verify vehicle
                  speed or gear state via vehicle sensors.)
                </span>
              </span>
            </label>

            <div className="flex flex-wrap items-center gap-3">
              <Button
                variant="brand"
                disabled={!effectiveDriverId || !parkedConfirmed || monitoringActive || busy}
                onClick={() => void handleStartChallenge()}
              >
                {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                Start Snake Challenge
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Main Split: Game Board + Camera & Head-Pose HUD */}
      <div className="grid items-start gap-6 lg:grid-cols-12">
        {/* Left: Snake Board & Score Controls */}
        <Card className="min-w-0 lg:col-span-7">
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Game Board ({gameState.gridSize}×{gameState.gridSize})</CardTitle>
                <CardDescription>
                  Collect {gameState.targetScore} apples using relative head movements
                </CardDescription>
              </div>
              <div className="flex items-center gap-2">
                <div className="hidden items-center gap-1 sm:flex" aria-hidden="true">
                  {Array.from({ length: gameState.targetScore }).map((_, idx) => (
                    <span
                      key={idx}
                      className={`h-2.5 w-2.5 rounded-full border transition-colors ${
                        idx < gameState.score
                          ? 'border-rose-600 bg-rose-500'
                          : 'border-slate-300 bg-slate-100'
                      }`}
                    />
                  ))}
                </div>
                <Badge variant={gameState.score >= gameState.targetScore ? 'low' : 'primary'}>
                  Score: {gameState.score} / {gameState.targetScore}
                </Badge>
              </div>
            </div>
            {/* Progress bar */}
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full bg-gradient-to-r from-blue-600 to-indigo-600 transition-all duration-200"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </CardHeader>

          <CardContent className="space-y-4">
            {/* Comprehensive Visual State Callouts */}
            {activeActivityId && streams.cameraError && (
              <div className="flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-900">
                <AlertTriangle className="h-4 w-4 shrink-0 text-red-600" />
                <span>Camera / Stream Error: {streams.cameraError}</span>
              </div>
            )}

            {activeActivityId && !streams.hasPreviewFrame && !streams.cameraError && (
              <div className="flex items-center gap-2 rounded-xl border border-blue-200 bg-blue-50/70 p-3 text-xs text-blue-900">
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-blue-600" />
                <span>Initializing shared backend camera stream...</span>
              </div>
            )}

            {activeActivityId &&
              streams.hasPreviewFrame &&
              !streams.cameraError &&
              (!pose || !pose.neutral_initialized) && (
                <div className="flex items-center gap-2 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3 text-xs text-indigo-900">
                  <Compass className="h-4 w-4 shrink-0 text-indigo-600" />
                  <span>
                    {pose?.message ||
                      'Initializing neutral head position — look straight ahead naturally.'}
                  </span>
                </div>
              )}

            {activeActivityId &&
              gameState.status === 'playing' &&
              trackingReady && (
                <div className="flex items-center justify-between gap-2 rounded-xl border border-emerald-200 bg-emerald-50/60 px-3 py-2 text-xs text-emerald-900">
                  <span className="flex items-center gap-1.5 font-medium">
                    <span className="h-2 w-2 rounded-full bg-emerald-500" />
                    Head control active — steering {gameState.direction}
                  </span>
                  <DirectionBadge direction={pose?.direction ?? 'NEUTRAL'} />
                </div>
              )}

            {gameState.status === 'paused' && (
              <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                <span>
                  {!trackingReady && activeActivityId
                    ? pauseReason || 'Face tracking unavailable — center a single face, then click Resume.'
                    : pauseReason || 'Game paused. Ensure single face tracking and click Resume.'}
                </span>
              </div>
            )}

            {gameState.status === 'game_over' && (
              <div className="flex flex-col gap-2 rounded-xl border border-red-200 bg-red-50 p-3.5 text-xs text-red-900 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <p className="font-semibold">Game Over — Self-Collision Detected</p>
                  <p className="mt-0.5">Final score: {gameState.score} / {gameState.targetScore}</p>
                </div>
                <div className="flex gap-2">
                  <Button size="sm" variant="brand" onClick={() => void handleRestart()} disabled={busy}>
                    <RotateCcw className="h-3.5 w-3.5" />
                    Restart
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => void handleExit()} disabled={busy}>
                    Exit
                  </Button>
                </div>
              </div>
            )}

            {(gameState.status === 'completed' || finishedRecord?.completion_status === 'completed') && (
              <div className="flex flex-col gap-3 rounded-xl border border-emerald-200 bg-emerald-50/80 p-4 text-xs text-emerald-950 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-start gap-2.5">
                  <Trophy className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
                  <div>
                    <p className="text-sm font-bold">
                      Challenge Complete! Score: {finishedRecord?.score ?? gameState.score} /{' '}
                      {finishedRecord?.target_score ?? gameState.targetScore}
                    </p>
                    <p className="mt-0.5 text-emerald-800">
                      {finishedRecord
                        ? `Completed in ${finishedRecord.duration_seconds.toFixed(1)}s. `
                        : ''}
                      Rest-break activity saved. Take adequate real rest before driving.
                    </p>
                  </div>
                </div>
                <div className="flex shrink-0 flex-wrap gap-2">
                  <Button size="sm" variant="brand" onClick={() => void navigate('/dashboard')}>
                    Return to Dashboard
                  </Button>
                </div>
              </div>
            )}

            {/* Enhanced 16x16 Grid Board */}
            <div className="mx-auto aspect-square w-full max-w-[420px] rounded-2xl border border-slate-200 bg-gradient-to-br from-slate-50 to-slate-100 p-2.5 shadow-inner">
              <div
                className="grid aspect-square h-full w-full min-h-[260px] overflow-hidden rounded-xl border border-slate-200 bg-white"
                style={{
                  gridTemplateColumns: `repeat(${gameState.gridSize}, minmax(0, 1fr))`,
                  gridTemplateRows: `repeat(${gameState.gridSize}, minmax(0, 1fr))`,
                }}
                role="grid"
                aria-label="Snake game board"
              >
                {Array.from({ length: gameState.gridSize * gameState.gridSize }).map((_, idx) => {
                  const x = idx % gameState.gridSize
                  const y = Math.floor(idx / gameState.gridSize)
                  const segIndex = gameState.snake.findIndex((seg) => seg.x === x && seg.y === y)
                  const isHead = segIndex === 0
                  const isBody = segIndex > 0
                  const isApple = gameState.apple?.x === x && gameState.apple?.y === y
                  const isChecker = (x + y) % 2 === 1

                  return (
                    <div
                      key={`${x}-${y}`}
                      role="gridcell"
                      aria-label={isHead ? 'Snake head' : isBody ? 'Snake body' : isApple ? 'Apple' : undefined}
                      className={`relative flex items-center justify-center ${
                        isChecker ? 'bg-slate-50/75' : 'bg-white'
                      }`}
                    >
                      {isHead ? (
                        <div className="relative h-[88%] w-[88%] rounded-[4px] bg-blue-600 shadow-xs">
                          <span
                            className={`absolute h-[20%] w-[20%] rounded-full bg-white ${
                              gameState.direction === 'LEFT'
                                ? 'left-[18%] top-[20%]'
                                : gameState.direction === 'RIGHT'
                                  ? 'right-[18%] top-[20%]'
                                  : gameState.direction === 'UP'
                                    ? 'left-[20%] top-[18%]'
                                    : 'left-[20%] bottom-[18%]'
                            }`}
                          />
                          <span
                            className={`absolute h-[20%] w-[20%] rounded-full bg-white ${
                              gameState.direction === 'LEFT'
                                ? 'left-[18%] bottom-[20%]'
                                : gameState.direction === 'RIGHT'
                                  ? 'right-[18%] bottom-[20%]'
                                  : gameState.direction === 'UP'
                                    ? 'right-[20%] top-[18%]'
                                    : 'right-[20%] bottom-[18%]'
                            }`}
                          />
                        </div>
                      ) : isBody ? (
                        <div
                          className={`h-[82%] w-[82%] rounded-[4px] ${
                            segIndex < 3 ? 'bg-emerald-500' : 'bg-emerald-400'
                          }`}
                        />
                      ) : isApple ? (
                        <div className="h-[78%] w-[78%] rounded-full bg-rose-500 shadow-xs ring-2 ring-rose-200" />
                      ) : null}
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Active Game Controls */}
            {activeActivityId && (
              <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                {gameState.status === 'playing' && (
                  <Button variant="outline" size="sm" onClick={handlePause}>
                    <Pause className="h-4 w-4" />
                    Pause
                  </Button>
                )}
                {gameState.status === 'paused' && (
                  <Button
                    variant="brand"
                    size="sm"
                    onClick={handleResume}
                    disabled={!trackingReady}
                  >
                    <Play className="h-4 w-4" />
                    Resume
                  </Button>
                )}
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void handleRestart()}
                  disabled={busy}
                >
                  <RotateCcw className="h-4 w-4" />
                  Restart
                </Button>
                <Button
                  variant="destructive"
                  size="sm"
                  onClick={() => void handleExit()}
                  disabled={busy}
                >
                  <Square className="h-4 w-4" />
                  Exit
                </Button>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Right: Webcam Preview & Head-Movement HUD */}
        <div className="min-w-0 space-y-4 lg:col-span-5">
          <CameraPreviewCanvas
            bindPreviewImage={streams.bindPreviewImage}
            hasPreviewFrame={streams.hasPreviewFrame}
            previewState={streams.previewState}
            previewFps={streams.clientPreviewFps}
            cameraError={streams.cameraError}
            workflowActive={Boolean(activeActivityId)}
            aspectClassName="aspect-[4/3] max-h-[280px] w-full"
            idleTitle="Head-Control Camera Idle"
            idleDescription="Confirm parked safety and click Start Snake Challenge to share the backend camera stream."
            overlayTopLeft={
              activeActivityId ? (
                <Badge
                  variant={trackingReady ? 'low' : 'moderate'}
                  className="bg-white/95 shadow-xs"
                >
                  {trackingReady ? 'Face Tracking Ready' : 'Tracking Needed'}
                </Badge>
              ) : undefined
            }
          />

          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="text-sm">Head-Movement HUD</CardTitle>
                <DirectionBadge direction={pose?.direction ?? 'UNAVAILABLE'} />
              </div>
              <CardDescription className="text-xs">
                {pose?.message ?? 'Waiting for live head-pose frames...'}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              <HeadDirectionPad direction={pose?.direction ?? 'UNAVAILABLE'} />

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Rel. Yaw / Pitch</p>
                  <p className="mt-0.5 font-mono font-semibold text-slate-900">
                    {pose
                      ? `${pose.relative_yaw.toFixed(3)} / ${pose.relative_pitch.toFixed(3)}`
                      : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Neutral Baseline</p>
                  <p className="mt-0.5 font-semibold text-slate-900">
                    {pose?.calibrated
                      ? 'Personalized Profile'
                      : pose?.neutral_initialized
                        ? 'Auto Initialized'
                        : 'Pending'}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-[11px] text-slate-600">
                <p>
                  <strong>Controls:</strong> Turn head left → <strong>LEFT</strong> · Turn head
                  right → <strong>RIGHT</strong> · Gently raise head → <strong>UP</strong> ·
                  Gently lower head → <strong>DOWN</strong>
                </p>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Recent Rest-Break Activity History */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-base">Recent Snake Rest-Break Activities</CardTitle>
          <CardDescription>
            Persisted parked break activity logs (separate from safety incidents)
          </CardDescription>
        </CardHeader>
        <CardContent>
          {(historyQuery.data ?? []).length === 0 ? (
            <p className="text-xs text-slate-500">No rest-break Snake challenges recorded yet.</p>
          ) : (
            <Table className="min-w-[600px]">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="min-w-[155px]">Started</TableHead>
                  <TableHead className="min-w-[160px]">Driver</TableHead>
                  <TableHead className="min-w-[95px]">Score</TableHead>
                  <TableHead className="min-w-[95px]">Duration</TableHead>
                  <TableHead className="min-w-[115px]">Status</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {(historyQuery.data ?? []).map((item) => (
                  <TableRow key={item.id}>
                    <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                      {formatDateTime(item.started_at)}
                    </TableCell>
                    <TableCell className="text-slate-700">
                      {item.display_name} ({item.driver_identifier})
                    </TableCell>
                    <TableCell className="whitespace-nowrap font-semibold text-slate-900 tabular-nums">
                      {item.score} / {item.target_score}
                    </TableCell>
                    <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                      {item.duration_seconds.toFixed(1)}s
                    </TableCell>
                    <TableCell className="whitespace-nowrap">
                      <Badge
                        variant={
                          item.completion_status === 'completed'
                            ? 'low'
                            : item.completion_status === 'active'
                              ? 'primary'
                              : 'neutral'
                        }
                      >
                        {item.completion_status === 'completed' && (
                          <CheckCircle2 className="mr-1 h-3 w-3 shrink-0" />
                        )}
                        {formatLabel(item.completion_status)}
                      </Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
