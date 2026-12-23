import { getWebSocketUrl } from '@/api/client'

export type WsConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'revoked'

export interface ManagedSocketCallbacks<TData> {
  onMessage: (data: TData) => void
  onStateChange?: (state: WsConnectionState) => void
  onAuthRevoked?: () => void
}

/**
 * Reusable WebSocket manager with controlled exponential backoff,
 * duplicate-connection prevention, and immediate stop on logout/1008 revocation.
 */
export class ManagedWebSocket<TData> {
  private readonly urlPath: string
  private readonly binaryType?: BinaryType
  private readonly callbacks: ManagedSocketCallbacks<TData>
  private socket: WebSocket | null = null
  private intentionallyClosed = false
  private reconnectAttempts = 0
  private reconnectTimer: number | null = null
  private state: WsConnectionState = 'disconnected'

  constructor(
    urlPath: string,
    callbacks: ManagedSocketCallbacks<TData>,
    options?: { binaryType?: BinaryType },
  ) {
    this.urlPath = urlPath
    this.callbacks = callbacks
    this.binaryType = options?.binaryType
  }

  private setState(next: WsConnectionState) {
    this.state = next
    this.callbacks.onStateChange?.(next)
  }

  connect() {
    if (
      this.socket &&
      (this.socket.readyState === WebSocket.OPEN ||
        this.socket.readyState === WebSocket.CONNECTING)
    ) {
      return
    }
    this.intentionallyClosed = false
    this.clearReconnectTimer()
    this.setState(this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting')

    const ws = new WebSocket(getWebSocketUrl(this.urlPath))
    if (this.binaryType) {
      ws.binaryType = this.binaryType
    }
    this.socket = ws

    ws.onopen = () => {
      if (this.socket !== ws) return
      this.reconnectAttempts = 0
      this.setState('connected')
    }

    ws.onmessage = (event) => {
      if (this.socket !== ws) return
      this.callbacks.onMessage(event.data as TData)
    }

    ws.onclose = (event) => {
      if (this.socket === ws) {
        this.socket = null
      }
      if (this.intentionallyClosed) {
        this.setState('disconnected')
        return
      }
      // 1008 Policy Violation signals revoked/expired auth or unauthorized origin -> stop reconnecting.
      if (event.code === 1008) {
        this.setState('revoked')
        this.callbacks.onAuthRevoked?.()
        return
      }
      this.scheduleReconnect()
    }

    ws.onerror = () => {
      // onclose handles state transition and backoff cleanly.
    }
  }

  private scheduleReconnect() {
    if (this.intentionallyClosed || this.state === 'revoked') return
    if (this.reconnectAttempts >= 6) {
      this.setState('disconnected')
      return
    }
    const delayMs = Math.min(8000, 600 * Math.pow(1.6, this.reconnectAttempts))
    this.reconnectAttempts += 1
    this.setState('reconnecting')
    this.clearReconnectTimer()
    this.reconnectTimer = window.setTimeout(() => {
      this.connect()
    }, delayMs)
  }

  private clearReconnectTimer() {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
  }

  disconnect() {
    this.intentionallyClosed = true
    this.reconnectAttempts = 0
    this.clearReconnectTimer()
    if (this.socket) {
      try {
        this.socket.close(1000, 'Client disconnect')
      } catch {
        // Ignore close errors during teardown.
      }
      this.socket = null
    }
    this.setState('disconnected')
  }
}
