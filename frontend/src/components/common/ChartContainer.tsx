import { AlertCircle } from 'lucide-react'
import type * as React from 'react'
import { ResponsiveContainer } from 'recharts'

import { Skeleton } from '@/components/ui/input'
import { cn } from '@/lib/utils'

interface ChartContainerProps {
  height?: number
  isLoading?: boolean
  isError?: boolean
  isEmpty?: boolean
  emptyTitle?: string
  emptyDetail?: string
  errorDetail?: string
  className?: string
  children: React.ReactElement
}

/**
 * Wraps Recharts charts in an explicit-pixel-height, min-w-0 container so CSS Grid /
 * Flex parents never collapse chart width or height to zero across viewports.
 */
export function ChartContainer({
  height = 260,
  isLoading = false,
  isError = false,
  isEmpty = false,
  emptyTitle = 'No data available',
  emptyDetail = 'No observations matched the active filters.',
  errorDetail = 'Unable to load chart data right now.',
  className,
  children,
}: ChartContainerProps) {
  if (isLoading) {
    return <Skeleton className={cn('w-full', className)} style={{ height }} />
  }

  if (isError) {
    return (
      <div
        className={cn(
          'flex flex-col items-center justify-center rounded-xl border border-red-200 bg-red-50/70 p-6 text-center text-xs text-red-700',
          className,
        )}
        style={{ minHeight: height }}
      >
        <AlertCircle className="mb-1.5 h-5 w-5" />
        <p className="font-medium">{errorDetail}</p>
      </div>
    )
  }

  if (isEmpty) {
    return (
      <div
        className={cn(
          'flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center',
          className,
        )}
        style={{ minHeight: height }}
      >
        <p className="text-sm font-medium text-slate-800">{emptyTitle}</p>
        <p className="mt-1 max-w-sm text-xs text-slate-500">{emptyDetail}</p>
      </div>
    )
  }

  return (
    <div className={cn('w-full min-w-0', className)} style={{ height }}>
      <ResponsiveContainer width="100%" height={height} minWidth={0}>
        {children}
      </ResponsiveContainer>
    </div>
  )
}
