import { ShieldCheck } from 'lucide-react'

import { cn } from '@/lib/utils'

export type BrandLogoSize = 'default' | 'header' | 'sidebar'

export function BrandLogo({
  collapsed = false,
  subtitle = 'Proactive Driver Safety System',
  size = 'default',
  className,
}: {
  collapsed?: boolean
  subtitle?: string
  size?: BrandLogoSize
  className?: string
}) {
  const isHeader = size === 'header'
  const isSidebar = size === 'sidebar'

  return (
    <div
      className={cn(
        'flex items-center',
        isHeader ? 'gap-3 sm:gap-3.5' : isSidebar ? 'gap-2' : 'gap-2.5',
        className,
      )}
    >
      <div
        className={cn(
          'sd-brand-gradient flex shrink-0 items-center justify-center text-white shadow-sm',
          isHeader
            ? 'h-11 w-11 rounded-xl shadow-md shadow-blue-600/20 sm:h-12 sm:w-12'
            : isSidebar
              ? 'h-9 w-9 rounded-xl shadow-sm'
              : 'h-10 w-10 rounded-xl',
        )}
      >
        <ShieldCheck
          className={cn(
            isHeader
              ? 'h-6 w-6 sm:h-7 sm:w-7'
              : 'h-5 w-5',
          )}
        />
      </div>
      {!collapsed && (
        <div className="min-w-0 leading-tight">
          <div
            className={cn(
              'truncate font-bold tracking-tight text-slate-900',
              isHeader
                ? 'text-[22px] sm:text-[25px]'
                : isSidebar
                  ? 'text-[17px]'
                  : 'text-base sm:text-lg',
            )}
          >
            DriveGuard
          </div>
          <div
            className={cn(
              'font-medium text-blue-600',
              isHeader
                ? 'truncate text-[12px] sm:text-[13px]'
                : isSidebar
                  ? 'whitespace-nowrap text-[9.5px] tracking-[-0.015em]'
                  : 'hidden truncate text-[11px] sm:block',
            )}
          >
            {subtitle}
          </div>
        </div>
      )}
    </div>
  )
}
