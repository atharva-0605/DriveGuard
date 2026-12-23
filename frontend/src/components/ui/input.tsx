import { Check, Eye, EyeOff } from 'lucide-react'
import * as React from 'react'

import { cn, evaluatePasswordStrength } from '@/lib/utils'

export const Input = React.forwardRef<
  HTMLInputElement,
  React.InputHTMLAttributes<HTMLInputElement>
>(({ className, type, ...props }, ref) => (
  <input
    type={type}
    className={cn(
      'flex h-10 w-full rounded-lg border border-slate-200 bg-white pl-3 pr-3 py-2 text-sm text-slate-900 shadow-[0_1px_2px_rgba(15,23,42,0.02)] transition-colors placeholder:text-slate-400 hover:border-slate-300 focus-visible:border-blue-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600/20 disabled:cursor-not-allowed disabled:bg-slate-50 disabled:text-slate-500',
      className,
    )}
    ref={ref}
    {...props}
  />
))
Input.displayName = 'Input'

export interface PasswordInputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, 'type'> {
  visible?: boolean
  onVisibilityChange?: (visible: boolean) => void
}

export const PasswordInput = React.forwardRef<HTMLInputElement, PasswordInputProps>(
  ({ className, visible, onVisibilityChange, ...props }, ref) => {
    const [internalVisible, setInternalVisible] = React.useState(false)
    const isControlled = typeof visible === 'boolean'
    const isShown = isControlled ? visible : internalVisible

    const toggle = () => {
      const next = !isShown
      if (!isControlled) {
        setInternalVisible(next)
      }
      onVisibilityChange?.(next)
    }

    return (
      <div className="relative w-full">
        <Input
          ref={ref}
          type={isShown ? 'text' : 'password'}
          className={cn('pr-11', className)}
          {...props}
        />
        <button
          type="button"
          onClick={toggle}
          className="absolute right-2 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-md text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
          aria-label={isShown ? 'Hide password' : 'Show password'}
          aria-pressed={isShown}
        >
          {isShown ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
        </button>
      </div>
    )
  },
)
PasswordInput.displayName = 'PasswordInput'

export function PasswordStrengthMeter({ password }: { password: string }) {
  const result = evaluatePasswordStrength(password)
  const barColors = [
    'bg-slate-200',
    'bg-red-500',
    'bg-amber-500',
    'bg-blue-600',
    'bg-emerald-600',
  ]
  const labelColors = [
    'text-slate-500',
    'text-red-600',
    'text-amber-700',
    'text-blue-700',
    'text-emerald-700',
  ]

  return (
    <div className="mt-1.5 space-y-2 pt-0.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-500">Password strength</span>
        <span className={cn('font-semibold', labelColors[result.score])}>
          {password.length === 0 ? 'Minimum 12 characters' : result.label}
        </span>
      </div>
      <div className="grid grid-cols-4 gap-1">
        {[1, 2, 3, 4].map((step) => (
          <div
            key={step}
            className={cn(
              'h-1.5 rounded-full transition-colors',
              result.score >= step ? barColors[result.score] : 'bg-slate-200',
            )}
          />
        ))}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-500">
        <span className={cn('inline-flex items-center gap-1', result.checks.minLength && 'text-emerald-700')}>
          <Check className={cn('h-3 w-3', result.checks.minLength ? 'opacity-100' : 'opacity-30')} />
          12+ characters
        </span>
        <span
          className={cn(
            'inline-flex items-center gap-1',
            result.checks.hasUpper && result.checks.hasLower && 'text-emerald-700',
          )}
        >
          <Check
            className={cn(
              'h-3 w-3',
              result.checks.hasUpper && result.checks.hasLower ? 'opacity-100' : 'opacity-30',
            )}
          />
          Upper &amp; lowercase
        </span>
        <span
          className={cn(
            'inline-flex items-center gap-1',
            (result.checks.hasNumber || result.checks.hasSymbol) && 'text-emerald-700',
          )}
        >
          <Check
            className={cn(
              'h-3 w-3',
              result.checks.hasNumber || result.checks.hasSymbol ? 'opacity-100' : 'opacity-30',
            )}
          />
          Number or symbol
        </span>
      </div>
    </div>
  )
}

export const Label = React.forwardRef<
  HTMLLabelElement,
  React.LabelHTMLAttributes<HTMLLabelElement>
>(({ className, ...props }, ref) => (
  <label
    ref={ref}
    className={cn('text-xs font-medium text-slate-700', className)}
    {...props}
  />
))
Label.displayName = 'Label'

export function Skeleton({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn('animate-pulse rounded-lg bg-slate-200/70', className)}
      {...props}
    />
  )
}
