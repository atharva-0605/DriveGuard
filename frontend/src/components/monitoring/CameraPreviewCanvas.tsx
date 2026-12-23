import { Maximize2, Minimize2, Video, VideoOff } from 'lucide-react'
import * as React from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { WsConnectionState } from '@/services/wsManager'

interface CameraPreviewCanvasProps {
  bindPreviewImage: (node: HTMLImageElement | null) => void
  hasPreviewFrame: boolean
  previewState: WsConnectionState
  previewFps: number
  cameraError: string | null
  workflowActive?: boolean
  idleTitle?: string
  idleDescription?: string
  overlayTopLeft?: React.ReactNode
  overlayBottom?: React.ReactNode
  className?: string
  aspectClassName?: string
}

export function CameraPreviewCanvas({
  bindPreviewImage,
  hasPreviewFrame,
  previewState,
  previewFps,
  cameraError,
  workflowActive = false,
  idleTitle = 'Camera Idle',
  idleDescription = 'Start biometric verification, calibration, or monitoring to stream live frames from the shared backend camera.',
  overlayTopLeft,
  overlayBottom,
  className,
  aspectClassName = 'aspect-[4/3]',
}: CameraPreviewCanvasProps) {
  const containerRef = React.useRef<HTMLDivElement | null>(null)
  const [isFullscreen, setIsFullscreen] = React.useState(false)

  React.useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement))
    }
    document.addEventListener('fullscreenchange', onFsChange)
    return () => document.removeEventListener('fullscreenchange', onFsChange)
  }, [])

  const toggleFullscreen = async () => {
    if (!containerRef.current) return
    if (document.fullscreenElement) {
      await document.exitFullscreen()
    } else {
      await containerRef.current.requestFullscreen()
    }
  }

  let statusLabel = 'Camera Idle'
  let badgeVariant: 'low' | 'moderate' | 'critical' | 'neutral' = 'neutral'
  let dotColor = 'bg-slate-400'

  if (cameraError) {
    statusLabel = 'Camera Error'
    badgeVariant = 'critical'
    dotColor = 'bg-red-500'
  } else if (previewState === 'connected' && hasPreviewFrame) {
    statusLabel = previewFps > 0 ? `Live · ${previewFps.toFixed(1)} FPS` : 'Live Feed'
    badgeVariant = 'low'
    dotColor = 'bg-emerald-500'
  } else if (previewState === 'connecting' || previewState === 'reconnecting') {
    statusLabel = previewState === 'reconnecting' ? 'Reconnecting' : 'Connecting'
    badgeVariant = 'moderate'
    dotColor = 'bg-amber-500'
  } else if (workflowActive) {
    statusLabel = 'Stream Unavailable'
    badgeVariant = 'moderate'
    dotColor = 'bg-amber-500'
  }

  return (
    <div
      ref={containerRef}
      className={cn(
        'relative mx-auto overflow-hidden rounded-xl border border-slate-200 bg-slate-900 shadow-inner',
        aspectClassName,
        className,
      )}
    >
      <img
        ref={bindPreviewImage}
        alt="Live shared backend camera preview"
        className={cn(
          'h-full w-full object-contain transition-opacity duration-150',
          hasPreviewFrame ? 'opacity-100' : 'opacity-0',
        )}
      />

      {!hasPreviewFrame && (
        <div className="sd-cockpit-grid absolute inset-0 flex flex-col items-center justify-center bg-slate-50/95 px-6 text-center">
          <div
            className={cn(
              'mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border shadow-xs',
              cameraError
                ? 'border-red-200 bg-red-50 text-red-600'
                : 'border-blue-200/80 bg-white text-blue-600',
            )}
          >
            {cameraError ? <VideoOff className="h-5 w-5" /> : <Video className="h-5 w-5" />}
          </div>
          <p className="text-sm font-semibold text-slate-900">
            {cameraError ? 'Camera Stream Unavailable' : idleTitle}
          </p>
          <p className="mt-1 max-w-sm text-xs leading-relaxed text-slate-500">
            {cameraError || idleDescription}
          </p>
        </div>
      )}

      <div className="pointer-events-none absolute left-3 right-3 top-3 flex items-start justify-between gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          {overlayTopLeft}
        </div>
        <div className="pointer-events-auto flex items-center gap-1.5">
          <Badge
            variant={badgeVariant}
            className="bg-white/95 shadow-sm backdrop-blur-xs"
          >
            <span className={cn('h-1.5 w-1.5 rounded-full', dotColor)} />
            {statusLabel}
          </Badge>
          <Button
            type="button"
            variant="outline"
            size="icon"
            onClick={() => void toggleFullscreen()}
            className="h-7 w-7 border-slate-200 bg-white/95 shadow-sm"
            aria-label={isFullscreen ? 'Exit fullscreen preview' : 'Enter fullscreen preview'}
          >
            {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </Button>
        </div>
      </div>

      {overlayBottom && (
        <div className="pointer-events-none absolute bottom-3 left-3 right-3">
          {overlayBottom}
        </div>
      )}
    </div>
  )
}
