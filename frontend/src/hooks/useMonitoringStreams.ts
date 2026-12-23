import * as React from 'react'

import { useAuth } from '@/context/AuthContext'
import { ManagedWebSocket, type WsConnectionState } from '@/services/wsManager'
import type {
  LiveTelemetryMessage,
  TelemetrySocketPayload,
  WsBiometricAuthMessage,
  WsCalibrationMessage,
  WsEnrollmentMessage,
  WsSnakeGameEndedMessage,
  WsSnakePoseMessage,
} from '@/types/api'

export interface MonitoringStreamsState {
  telemetryState: WsConnectionState
  previewState: WsConnectionState
  isStale: boolean
  liveTelemetry: LiveTelemetryMessage | null
  biometricAuthEvent: WsBiometricAuthMessage | null
  enrollmentEvent: WsEnrollmentMessage | null
  calibrationEvent: WsCalibrationMessage | null
  snakePoseEvent: WsSnakePoseMessage | null
  cameraError: string | null
  clientPreviewFps: number
  hasPreviewFrame: boolean
  bindPreviewImage: (node: HTMLImageElement | null) => void
  reconnect: () => void
  clearWorkflowEvents: () => void
}

export interface MonitoringStreamCallbacks {
  onEnrollment?: (msg: WsEnrollmentMessage) => void
  onCalibration?: (msg: WsCalibrationMessage) => void
  onBiometricAuth?: (msg: WsBiometricAuthMessage) => void
  onSnakePose?: (msg: WsSnakePoseMessage) => void
  onSnakeGameEnded?: (msg: WsSnakeGameEndedMessage) => void
}

/**
 * Coordinates authenticated /ws/telemetry (JSON) and /ws/preview (binary JPEG Blob)
 * without re-rendering React on every incoming video frame.
 */
export function useMonitoringStreams(
  enabled: boolean,
  callbacks?: MonitoringStreamCallbacks,
): MonitoringStreamsState {
  const { isAuthenticated, clearLocalAuth } = useAuth()
  const active = enabled && isAuthenticated

  const callbacksRef = React.useRef<MonitoringStreamCallbacks | undefined>(callbacks)
  React.useEffect(() => {
    callbacksRef.current = callbacks
  })

  const [telemetryState, setTelemetryState] = React.useState<WsConnectionState>('disconnected')
  const [previewState, setPreviewState] = React.useState<WsConnectionState>('disconnected')
  const [liveTelemetry, setLiveTelemetry] = React.useState<LiveTelemetryMessage | null>(null)
  const [biometricAuthEvent, setBiometricAuthEvent] =
    React.useState<WsBiometricAuthMessage | null>(null)
  const [enrollmentEvent, setEnrollmentEvent] = React.useState<WsEnrollmentMessage | null>(null)
  const [calibrationEvent, setCalibrationEvent] =
    React.useState<WsCalibrationMessage | null>(null)
  const [snakePoseEvent, setSnakePoseEvent] = React.useState<WsSnakePoseMessage | null>(null)
  const [cameraError, setCameraError] = React.useState<string | null>(null)
  const [isStale, setIsStale] = React.useState(false)
  const [clientPreviewFps, setClientPreviewFps] = React.useState(0)
  const [hasPreviewFrame, setHasPreviewFrame] = React.useState(false)

  const imgRef = React.useRef<HTMLImageElement | null>(null)
  const currentObjectUrlRef = React.useRef<string | null>(null)
  const previewFrameTimesRef = React.useRef<number[]>([])
  const lastTelemetryAtRef = React.useRef<number>(0)
  const hasFrameFlagRef = React.useRef(false)

  const telemetryWsRef = React.useRef<ManagedWebSocket<string> | null>(null)
  const previewWsRef = React.useRef<ManagedWebSocket<Blob> | null>(null)

  const revokeCurrentPreviewUrl = React.useCallback(() => {
    if (currentObjectUrlRef.current) {
      URL.revokeObjectURL(currentObjectUrlRef.current)
      currentObjectUrlRef.current = null
    }
  }, [])

  const bindPreviewImage = React.useCallback((node: HTMLImageElement | null) => {
    imgRef.current = node
    if (node && currentObjectUrlRef.current) {
      node.src = currentObjectUrlRef.current
    }
  }, [])

  const clearWorkflowEvents = React.useCallback(() => {
    setLiveTelemetry(null)
    setBiometricAuthEvent(null)
    setEnrollmentEvent(null)
    setCalibrationEvent(null)
    setSnakePoseEvent(null)
    setCameraError(null)
    setIsStale(false)
    lastTelemetryAtRef.current = 0
  }, [])

  React.useEffect(() => {
    if (!active) {
      telemetryWsRef.current?.disconnect()
      previewWsRef.current?.disconnect()
      revokeCurrentPreviewUrl()
      hasFrameFlagRef.current = false
      previewFrameTimesRef.current = []
      lastTelemetryAtRef.current = 0
      return
    }

    const handleAuthRevoked = () => {
      telemetryWsRef.current?.disconnect()
      previewWsRef.current?.disconnect()
      clearLocalAuth()
    }

    const telWs = new ManagedWebSocket<string>('/api/v1/ws/telemetry', {
      onStateChange: (nextState) => {
        setTelemetryState(nextState)
        if (nextState === 'disconnected' || nextState === 'revoked') {
          setLiveTelemetry(null)
          setSnakePoseEvent(null)
          setIsStale(false)
        }
      },
      onAuthRevoked: handleAuthRevoked,
      onMessage: (raw) => {
        try {
          const msg = JSON.parse(raw) as TelemetrySocketPayload
          lastTelemetryAtRef.current = performance.now()
          setIsStale(false)
          if (msg.type === 'connected') {
            setLiveTelemetry(msg.latest_telemetry ?? null)
          } else if (msg.type === 'telemetry') {
            setCameraError(null)
            setLiveTelemetry(msg)
          } else if (msg.type === 'biometric_auth') {
            setCameraError(null)
            setBiometricAuthEvent(msg)
            callbacksRef.current?.onBiometricAuth?.(msg)
          } else if (msg.type === 'enrollment') {
            setCameraError(null)
            setEnrollmentEvent(msg)
            callbacksRef.current?.onEnrollment?.(msg)
          } else if (msg.type === 'calibration') {
            setCameraError(null)
            setCalibrationEvent(msg)
            callbacksRef.current?.onCalibration?.(msg)
          } else if (msg.type === 'camera_error') {
            setCameraError(msg.message)
          } else if (msg.type === 'session_ended') {
            setLiveTelemetry(null)
            setIsStale(false)
          } else if (msg.type === 'snake_pose') {
            setCameraError(null)
            setSnakePoseEvent(msg)
            callbacksRef.current?.onSnakePose?.(msg)
          } else if (msg.type === 'snake_game_ended') {
            setSnakePoseEvent(null)
            callbacksRef.current?.onSnakeGameEnded?.(msg)
          }
        } catch {
          // Ignore malformed non-JSON messages cleanly.
        }
      },
    })

    const prevWs = new ManagedWebSocket<Blob>(
      '/api/v1/ws/preview',
      {
        onStateChange: setPreviewState,
        onAuthRevoked: handleAuthRevoked,
        onMessage: (blob) => {
          if (!(blob instanceof Blob)) return
          const nextUrl = URL.createObjectURL(blob)
          const oldUrl = currentObjectUrlRef.current
          currentObjectUrlRef.current = nextUrl
          if (imgRef.current) {
            imgRef.current.src = nextUrl
          }
          if (oldUrl) {
            // Release previous frame URL immediately so zero frame history accumulates.
            window.setTimeout(() => URL.revokeObjectURL(oldUrl), 50)
          }
          if (!hasFrameFlagRef.current) {
            hasFrameFlagRef.current = true
            setHasPreviewFrame(true)
          }
          const now = performance.now()
          const list = previewFrameTimesRef.current
          list.push(now)
          if (list.length > 40) list.shift()
        },
      },
      { binaryType: 'blob' },
    )

    telemetryWsRef.current = telWs
    previewWsRef.current = prevWs
    telWs.connect()
    prevWs.connect()

    const metricTimer = window.setInterval(() => {
      const now = performance.now()
      const recent = previewFrameTimesRef.current.filter((t) => now - t <= 2000)
      previewFrameTimesRef.current = recent
      if (recent.length >= 2) {
        const span = (recent[recent.length - 1] - recent[0]) / 1000
        setClientPreviewFps(span > 0 ? Math.round(((recent.length - 1) / span) * 10) / 10 : 0)
      } else {
        setClientPreviewFps(0)
      }
      if (lastTelemetryAtRef.current > 0 && now - lastTelemetryAtRef.current > 3500) {
        setIsStale(true)
      }
    }, 500)

    return () => {
      window.clearInterval(metricTimer)
      telWs.disconnect()
      prevWs.disconnect()
      revokeCurrentPreviewUrl()
    }
  }, [active, clearLocalAuth, revokeCurrentPreviewUrl])

  const reconnect = React.useCallback(() => {
    if (!active) return
    telemetryWsRef.current?.disconnect()
    previewWsRef.current?.disconnect()
    telemetryWsRef.current?.connect()
    previewWsRef.current?.connect()
  }, [active])

  return {
    telemetryState: active ? telemetryState : 'disconnected',
    previewState: active ? previewState : 'disconnected',
    isStale: active ? isStale : false,
    liveTelemetry: active ? liveTelemetry : null,
    biometricAuthEvent,
    enrollmentEvent,
    calibrationEvent,
    snakePoseEvent: active ? snakePoseEvent : null,
    cameraError: active ? cameraError : null,
    clientPreviewFps: active ? clientPreviewFps : 0,
    hasPreviewFrame: active && hasPreviewFrame,
    bindPreviewImage,
    reconnect,
    clearWorkflowEvents,
  }
}
