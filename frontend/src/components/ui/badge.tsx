import { cva, type VariantProps } from 'class-variance-authority'
import * as React from 'react'

import { cn } from '@/lib/utils'

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors',
  {
    variants: {
      variant: {
        neutral: 'border-slate-200 bg-slate-100 text-slate-700',
        primary: 'border-blue-200 bg-blue-50 text-blue-700',
        indigo: 'border-indigo-200 bg-indigo-50 text-indigo-700',
        low: 'border-emerald-200 bg-emerald-50 text-emerald-700',
        moderate: 'border-amber-200 bg-amber-50 text-amber-800',
        high: 'border-orange-200 bg-orange-50 text-orange-800',
        critical: 'border-red-200 bg-red-50 text-red-700',
      },
    },
    defaultVariants: {
      variant: 'neutral',
    },
  },
)

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />
}
