import { RefreshCw, RotateCcw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Input, Label } from '@/components/ui/input'
import {
  buildPresetDateRange,
  type DatePreset,
  type DateRangeState,
} from '@/lib/dateFilters'
import type { DriverProfileResponse } from '@/types/api'

const PRESET_OPTIONS: Array<{ value: DatePreset; label: string }> = [
  { value: 'today', label: 'Today' },
  { value: 'last_7_days', label: 'Last 7 days' },
  { value: 'last_30_days', label: 'Last 30 days' },
  { value: 'all', label: 'All time' },
  { value: 'custom', label: 'Custom' },
]

interface AnalyticsFilterBarProps {
  drivers: DriverProfileResponse[]
  driverId: string
  onDriverChange: (driverId: string) => void
  dateRange: DateRangeState
  onDateRangeChange: (next: DateRangeState) => void
  onReset: () => void
  onRefresh: () => void
  isFetching?: boolean
  extraControls?: React.ReactNode
}

export function AnalyticsFilterBar({
  drivers,
  driverId,
  onDriverChange,
  dateRange,
  onDateRangeChange,
  onReset,
  onRefresh,
  isFetching = false,
  extraControls,
}: AnalyticsFilterBarProps) {
  return (
    <Card>
      <CardContent className="space-y-4 p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-48 space-y-1">
              <Label htmlFor="filter-driver">Driver</Label>
              <select
                id="filter-driver"
                value={driverId}
                onChange={(e) => onDriverChange(e.target.value)}
                className="h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
              >
                <option value="">All account drivers</option>
                {drivers.map((d) => (
                  <option key={d.driver_identifier} value={d.driver_identifier}>
                    {d.display_name} ({d.driver_identifier})
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <Label>Date Range</Label>
              <div className="flex flex-wrap gap-1.5">
                {PRESET_OPTIONS.map((opt) => {
                  const active = dateRange.preset === opt.value
                  return (
                    <Button
                      key={opt.value}
                      type="button"
                      size="sm"
                      variant={active ? 'default' : 'outline'}
                      onClick={() => onDateRangeChange(buildPresetDateRange(opt.value))}
                    >
                      {opt.label}
                    </Button>
                  )
                })}
              </div>
            </div>

            {dateRange.preset === 'custom' && (
              <div className="flex flex-wrap items-end gap-2">
                <div className="space-y-1">
                  <Label htmlFor="filter-from">From (Local)</Label>
                  <Input
                    id="filter-from"
                    type="date"
                    value={dateRange.customFrom}
                    onChange={(e) =>
                      onDateRangeChange({ ...dateRange, customFrom: e.target.value })
                    }
                    className="h-9 w-40"
                  />
                </div>
                <div className="space-y-1">
                  <Label htmlFor="filter-to">To (Local)</Label>
                  <Input
                    id="filter-to"
                    type="date"
                    value={dateRange.customTo}
                    onChange={(e) =>
                      onDateRangeChange({ ...dateRange, customTo: e.target.value })
                    }
                    className="h-9 w-40"
                  />
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" variant="outline" size="sm" onClick={onReset}>
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Filters
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={onRefresh}
              disabled={isFetching}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? 'animate-spin' : ''}`} />
              Refresh
            </Button>
          </div>
        </div>

        {extraControls && (
          <div className="border-t border-slate-100 pt-3">{extraControls}</div>
        )}
      </CardContent>
    </Card>
  )
}
