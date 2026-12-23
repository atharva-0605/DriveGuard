import { motion } from 'framer-motion'

import { Badge } from '@/components/ui/badge'
import { cn, formatLabel } from '@/lib/utils'

interface RiskGaugeProps {
  score: number | null
  level: 'low' | 'moderate' | 'high' | 'critical' | null
  availability: string
  isPartialScore?: boolean
  trend?: string
  compact?: boolean
}

const LEVEL_COLORS: Record<
  string,
  { stroke: string; text: string; badge: 'low' | 'moderate' | 'high' | 'critical' | 'neutral' }
> = {
  low: { stroke: '#10B981', text: 'text-emerald-700', badge: 'low' },
  moderate: { stroke: '#F59E0B', text: 'text-amber-700', badge: 'moderate' },
  high: { stroke: '#F97316', text: 'text-orange-700', badge: 'high' },
  critical: { stroke: '#EF4444', text: 'text-red-700', badge: 'critical' },
  unavailable: { stroke: '#94A3B8', text: 'text-slate-500', badge: 'neutral' },
}

export function RiskGauge({
  score,
  level,
  availability,
  isPartialScore = false,
  trend = 'unknown',
  compact = false,
}: RiskGaugeProps) {
  const isAvailable = availability !== 'unavailable' && availability !== 'standby'
  const hasScore = isAvailable && score !== null && level !== null
  const clamped = hasScore ? Math.max(0, Math.min(100, score)) : 0
  const palette = LEVEL_COLORS[hasScore && level ? level : 'unavailable']

  const radius = 84
  const circumference = Math.PI * radius
  const dashOffset = circumference * (1 - clamped / 100)

  return (
    <div className="flex flex-col items-center">
      <div
        className={cn(
          'relative flex items-end justify-center',
          compact ? 'h-[112px] w-[190px]' : 'h-[132px] w-[220px]',
        )}
      >
        <svg viewBox="0 0 210 120" className="h-full w-full overflow-visible" aria-hidden="true">
          <path
            d="M 21 104 A 84 84 0 0 1 189 104"
            fill="none"
            stroke="#E2E8F0"
            strokeWidth="16"
            strokeLinecap="round"
          />
          {hasScore && (
            <motion.path
              d="M 21 104 A 84 84 0 0 1 189 104"
              fill="none"
              stroke={palette.stroke}
              strokeWidth="16"
              strokeLinecap="round"
              strokeDasharray={circumference}
              initial={{ strokeDashoffset: circumference }}
              animate={{ strokeDashoffset: dashOffset }}
              transition={{ duration: 0.35, ease: 'easeOut' }}
            />
          )}
        </svg>

        <div className="absolute bottom-2 flex flex-col items-center text-center">
          <span
            className={cn(
              'font-bold tabular-nums tracking-tight',
              compact ? 'text-2xl' : 'text-3xl',
              palette.text,
            )}
          >
            {hasScore ? Math.round(clamped) : '—'}
          </span>
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            {hasScore
              ? 'Heuristic Index / 100'
              : availability === 'standby'
                ? 'Session Standby'
                : 'Monitoring Unavailable'}
          </span>
        </div>
      </div>

      <div className="mt-2.5 flex flex-wrap items-center justify-center gap-1.5">
        <Badge variant={palette.badge}>
          {hasScore && level ? `${level.toUpperCase()} RISK` : 'NO LIVE SCORE'}
        </Badge>
        <Badge variant={hasScore && availability === 'available' ? 'primary' : 'neutral'}>
          {availability === 'standby' ? 'Standby' : formatLabel(availability)}
        </Badge>
        {isPartialScore && hasScore && <Badge variant="moderate">Partial Coverage</Badge>}
        {hasScore && (
          <span className="text-[11px] font-medium text-slate-500">
            Trend: {formatLabel(trend)}
          </span>
        )}
      </div>
    </div>
  )
}
