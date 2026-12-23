import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  Eye,
  Info,
  Search,
  ShieldAlert,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { analyticsApi, driversApi } from '@/api/endpoints'
import { AnalyticsFilterBar } from '@/components/analytics/AnalyticsFilterBar'
import { ChartContainer } from '@/components/common/ChartContainer'
import { PageHeader } from '@/components/common/PageHeader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input, Label, Skeleton } from '@/components/ui/input'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { useToast } from '@/components/ui/toast'
import { downloadCsvFile } from '@/lib/csvExport'
import {
  DEFAULT_DATE_RANGE,
  resolveUtcDateBounds,
  type DateRangeState,
} from '@/lib/dateFilters'
import {
  formatDateTimeWithSeconds,
  formatIncidentResolutionLabel,
  formatLabel,
} from '@/lib/utils'
import type { IncidentResponse } from '@/types/api'

const PAGE_SIZE = 20

const STANDARD_CATEGORIES = [
  'prolonged_eye_closure',
  'high_fatigue',
  'elevated_fatigue',
  'sustained_looking_away',
  'repeated_head_nodding',
  'suspected_phone_usage',
  'multiple_severe_indicators',
  'driver_not_visible',
  'monitoring_degraded',
  'monitoring_unavailable',
  'rest_recommended',
]

function severityVariant(sev: string) {
  const s = sev.toLowerCase()
  if (s === 'critical') return 'critical' as const
  if (s === 'high') return 'high' as const
  if (s === 'warning') return 'moderate' as const
  return 'primary' as const
}

function resolutionVariant(
  status: string,
  reason?: string | null,
  endedAt?: string | null,
) {
  const label = formatIncidentResolutionLabel(status, reason, endedAt)
  if (label === 'Resolved') return 'low' as const
  if (label === 'Unresolved at Session End') return 'moderate' as const
  const s = status.toLowerCase()
  if (s === 'active' || s === 'escalated') return 'critical' as const
  if (s === 'acknowledged') return 'moderate' as const
  return 'neutral' as const
}

export function IncidentHistoryPage() {
  const { pushToast } = useToast()

  const [driverId, setDriverId] = useState('')
  const [dateRange, setDateRange] = useState<DateRangeState>(DEFAULT_DATE_RANGE)
  const [categoryFilter, setCategoryFilter] = useState('')
  const [severityFilter, setSeverityFilter] = useState('')
  const [resolutionFilter, setResolutionFilter] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [page, setPage] = useState(0)

  const [selectedIncident, setSelectedIncident] = useState<IncidentResponse | null>(null)

  useEffect(() => {
    const id = window.setTimeout(() => {
      setDebouncedSearch(searchInput.trim())
      setPage(0)
    }, 300)
    return () => window.clearTimeout(id)
  }, [searchInput])

  const utcBounds = useMemo(() => resolveUtcDateBounds(dateRange), [dateRange])

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const categoriesQuery = useQuery({
    queryKey: ['analytics', 'incident-categories', driverId, utcBounds.start_from, utcBounds.start_to],
    queryFn: () =>
      analyticsApi.incidentCategories({
        driver_id: driverId || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
      }),
  })

  const incidentsQuery = useQuery({
    queryKey: [
      'analytics',
      'incidents',
      driverId,
      utcBounds.start_from,
      utcBounds.start_to,
      categoryFilter,
      severityFilter,
      resolutionFilter,
      debouncedSearch,
      page,
    ],
    queryFn: () =>
      analyticsApi.incidents({
        driver_id: driverId || undefined,
        category: categoryFilter || undefined,
        severity: severityFilter || undefined,
        resolution_status: resolutionFilter || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
        search: debouncedSearch || undefined,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  })

  const drivers = useMemo(() => driversQuery.data ?? [], [driversQuery.data])
  const driverByPk = useMemo(() => {
    const map = new Map<number, { id: string; name: string }>()
    for (const d of drivers) {
      map.set(d.id, { id: d.driver_identifier, name: d.display_name })
    }
    return map
  }, [drivers])

  const categoryCounts = useMemo(() => categoriesQuery.data ?? {}, [categoriesQuery.data])
  const categoryOptions = useMemo(() => {
    const set = new Set<string>([...STANDARD_CATEGORIES, ...Object.keys(categoryCounts)])
    return Array.from(set).sort()
  }, [categoryCounts])

  const categoryChartData = useMemo(
    () =>
      Object.entries(categoryCounts)
        .map(([cat, count]) => ({ category: formatLabel(cat), count }))
        .sort((a, b) => b.count - a.count),
    [categoryCounts],
  )
  const categoryChartHeight = Math.max(210, categoryChartData.length * 42 + 44)

  const items = incidentsQuery.data?.items ?? []
  const totalMatching = incidentsQuery.data?.total ?? items.length
  const totalPages = Math.max(1, Math.ceil(totalMatching / PAGE_SIZE))

  const pageResolvedCount = items.filter((i) => i.resolution_status.toLowerCase() === 'resolved').length
  const pageCriticalCount = items.filter((i) => i.max_severity.toLowerCase() === 'critical').length
  const pagePeakRisk = items.reduce<number | null>(
    (acc, i) => (i.peak_risk_score != null && (acc == null || i.peak_risk_score > acc) ? i.peak_risk_score : acc),
    null,
  )

  const handleExportCurrentPage = () => {
    if (items.length === 0) return
    downloadCsvFile(
      `driveguard-incidents-page-${page + 1}.csv`,
      items,
      [
        { header: 'incident_id', value: (i) => i.incident_identifier },
        { header: 'session_id', value: (i) => i.monitoring_session_id },
        {
          header: 'driver',
          value: (i) => {
            const drv = driverByPk.get(i.driver_pk)
            return drv ? `${drv.name} (${drv.id})` : `driver_pk_${i.driver_pk}`
          },
        },
        { header: 'category', value: (i) => i.category },
        { header: 'initial_severity', value: (i) => i.initial_severity },
        { header: 'max_severity', value: (i) => i.max_severity },
        { header: 'started_at_utc', value: (i) => i.started_at },
        { header: 'ended_at_utc', value: (i) => i.ended_at ?? 'NOT_ENDED' },
        { header: 'duration_seconds', value: (i) => i.duration_seconds },
        { header: 'peak_risk_score', value: (i) => i.peak_risk_score ?? 'UNAVAILABLE' },
        { header: 'supporting_factors', value: (i) => i.supporting_risk_factors.join('; ') },
        { header: 'acknowledged', value: (i) => i.acknowledged },
        { header: 'resolution_status', value: (i) => i.resolution_status },
        { header: 'resolution_reason', value: (i) => i.resolution_reason },
        { header: 'escalation_count', value: (i) => i.escalation_count },
        { header: 'notification_count', value: (i) => i.notification_count },
        { header: 'is_integrity_incident', value: (i) => i.is_integrity_incident },
      ],
    )
    pushToast({
      title: 'Incidents CSV exported',
      description: `Exported ${items.length} incidents from page ${page + 1} (of ${totalMatching} matching).`,
      tone: 'info',
    })
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Incident History"
        description="Inspect persisted safety and monitoring-integrity incidents across driving sessions."
        actions={
          <Button
            variant="outline"
            size="sm"
            disabled={items.length === 0}
            onClick={handleExportCurrentPage}
            title="Exports the rows on the currently displayed page"
          >
            <Download className="h-4 w-4" />
            Export Current Page CSV ({items.length})
          </Button>
        }
      />

      <AnalyticsFilterBar
        drivers={drivers}
        driverId={driverId}
        onDriverChange={(next) => {
          setDriverId(next)
          setPage(0)
        }}
        dateRange={dateRange}
        onDateRangeChange={(next) => {
          setDateRange(next)
          setPage(0)
        }}
        onReset={() => {
          setDriverId('')
          setDateRange(DEFAULT_DATE_RANGE)
          setCategoryFilter('')
          setSeverityFilter('')
          setResolutionFilter('')
          setSearchInput('')
          setDebouncedSearch('')
          setPage(0)
        }}
        onRefresh={() => {
          void incidentsQuery.refetch()
          void categoriesQuery.refetch()
        }}
        isFetching={incidentsQuery.isFetching || categoriesQuery.isFetching}
        extraControls={
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <div className="space-y-1 sm:col-span-2">
              <Label htmlFor="inc-search">Search category, session, recommendation, or driver</Label>
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <Input
                  id="inc-search"
                  placeholder="Search full incident history..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  className="h-9 pl-10"
                />
              </div>
            </div>

            <div className="space-y-1">
              <Label htmlFor="inc-cat">Category</Label>
              <select
                id="inc-cat"
                value={categoryFilter}
                onChange={(e) => {
                  setCategoryFilter(e.target.value)
                  setPage(0)
                }}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800"
              >
                <option value="">All categories</option>
                {categoryOptions.map((c) => (
                  <option key={c} value={c}>
                    {formatLabel(c)}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <Label htmlFor="inc-sev">Max Severity</Label>
              <select
                id="inc-sev"
                value={severityFilter}
                onChange={(e) => {
                  setSeverityFilter(e.target.value)
                  setPage(0)
                }}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800"
              >
                <option value="">All severities</option>
                <option value="critical">Critical</option>
                <option value="high">High</option>
                <option value="warning">Warning</option>
                <option value="info">Info</option>
              </select>
            </div>

            <div className="space-y-1">
              <Label htmlFor="inc-res">Resolution Status</Label>
              <select
                id="inc-res"
                value={resolutionFilter}
                onChange={(e) => {
                  setResolutionFilter(e.target.value)
                  setPage(0)
                }}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800"
              >
                <option value="">All statuses</option>
                <option value="active">Active</option>
                <option value="escalated">Escalated</option>
                <option value="acknowledged">Acknowledged</option>
                <option value="resolved">Resolved</option>
                <option value="expired">Expired</option>
              </select>
            </div>
          </div>
        }
      />

      {/* Summary & Category Chart */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="grid min-w-0 gap-4 sm:grid-cols-2 lg:col-span-5">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs font-medium text-slate-500">Matching Incidents</CardTitle>
            </CardHeader>
            <CardContent>
              {incidentsQuery.isLoading ? (
                <Skeleton className="h-8 w-16" />
              ) : (
                <div className="text-2xl font-bold text-slate-900">{totalMatching}</div>
              )}
              <p className="mt-1 text-xs text-slate-500">Across full filtered history</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs font-medium text-slate-500">
                Page Critical / Resolved
              </CardTitle>
            </CardHeader>
            <CardContent>
              {incidentsQuery.isLoading ? (
                <Skeleton className="h-8 w-20" />
              ) : (
                <div className="text-2xl font-bold text-slate-900">
                  {pageCriticalCount} / {pageResolvedCount}
                </div>
              )}
              <p className="mt-1 text-xs text-slate-500">On displayed page ({items.length} rows)</p>
            </CardContent>
          </Card>

          <Card className="sm:col-span-2">
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center justify-between text-xs font-medium text-slate-500">
                <span>Peak Risk on Current Page</span>
                <Activity className="h-4 w-4 text-orange-600" />
              </CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-1.5">
              <span className="text-2xl font-bold text-slate-900">
                {pagePeakRisk != null ? pagePeakRisk.toFixed(1) : '—'}
              </span>
              <span className="text-xs leading-relaxed text-slate-500">
                Session end or alert acknowledgement never resolves an incident falsely.
              </span>
            </CardContent>
          </Card>
        </div>

        <Card className="min-w-0 lg:col-span-7">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-blue-600" />
              Incident Category Distribution
            </CardTitle>
            <CardDescription>
              Unique incident counts grouped by category across matching records
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={categoryChartHeight}
              isLoading={categoriesQuery.isLoading}
              isError={categoriesQuery.isError}
              isEmpty={categoryChartData.length === 0}
              emptyTitle="No incidents recorded"
              emptyDetail="No incidents recorded for the selected driver and date filter."
            >
              <BarChart
                data={categoryChartData}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 4, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis
                  type="category"
                  dataKey="category"
                  width={205}
                  interval={0}
                  tick={{ fontSize: 11, fill: '#334155' }}
                />
                <Tooltip
                  formatter={(value) => [String(value ?? 0), 'Incidents']}
                  labelFormatter={(label) => String(label ?? '')}
                />
                <Bar dataKey="count" name="Count" fill="#6366F1" radius={[0, 6, 6, 0]} maxBarSize={28} />
              </BarChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      {/* Incidents Table */}
      <Card>
        <CardHeader className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle>Persisted Incidents</CardTitle>
            <CardDescription>
              Read-only audit trail · Showing {items.length} of {totalMatching} matching incidents
            </CardDescription>
          </div>
          <Badge variant="neutral">
            Page {page + 1} of {totalPages}
          </Badge>
        </CardHeader>
        <CardContent>
          {incidentsQuery.isLoading ? (
            <div className="space-y-2.5">
              <Skeleton className="h-12 w-full" />
              <Skeleton className="h-12 w-full" />
            </div>
          ) : incidentsQuery.isError ? (
            <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-center text-xs text-red-700">
              Unable to load incident records.
            </div>
          ) : items.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-8 text-center">
              <p className="text-sm font-medium text-slate-800">No safety incidents match these filters</p>
              <p className="mt-1 text-xs text-slate-500">
                Clean monitoring runs or strict category/severity filters yield zero incident rows.
              </p>
            </div>
          ) : (
            <Table className="min-w-[1140px]">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="min-w-[180px]">Category</TableHead>
                  <TableHead className="min-w-[105px]">Severity</TableHead>
                  <TableHead className="min-w-[150px]">Driver</TableHead>
                  <TableHead className="min-w-[135px]">Session</TableHead>
                  <TableHead className="min-w-[170px]">Started</TableHead>
                  <TableHead className="min-w-[100px]">Duration</TableHead>
                  <TableHead className="min-w-[105px]">Peak Risk</TableHead>
                  <TableHead className="min-w-[85px]">Ack</TableHead>
                  <TableHead className="min-w-[170px]">Resolution</TableHead>
                  <TableHead className="min-w-[95px] text-right">Inspect</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {items.map((inc) => {
                  const drv = driverByPk.get(inc.driver_pk)
                  return (
                    <TableRow key={inc.incident_identifier}>
                      <TableCell className="font-medium text-slate-900">
                        <div>{formatLabel(inc.category)}</div>
                        {inc.is_integrity_incident && (
                          <span className="text-[10px] font-normal text-slate-500">
                            Monitoring Integrity
                          </span>
                        )}
                      </TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge variant={severityVariant(inc.max_severity)}>
                          {formatLabel(inc.max_severity)}
                        </Badge>
                      </TableCell>
                      <TableCell className="text-slate-700">
                        {drv ? `${drv.name} (${drv.id})` : `Driver #${inc.driver_pk}`}
                      </TableCell>
                      <TableCell className="whitespace-nowrap font-mono text-[11px]">
                        <Link
                          to={`/sessions/${encodeURIComponent(inc.monitoring_session_id)}`}
                          title={inc.monitoring_session_id}
                          className="inline-flex items-center gap-1 whitespace-nowrap text-blue-600 hover:underline"
                        >
                          {inc.monitoring_session_id.slice(0, 12)}…
                          <ExternalLink className="h-3 w-3 shrink-0" />
                        </Link>
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {formatDateTimeWithSeconds(inc.started_at)}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {inc.duration_seconds.toFixed(1)}s
                      </TableCell>
                      <TableCell className="whitespace-nowrap font-medium text-slate-800 tabular-nums">
                        {inc.peak_risk_score != null ? inc.peak_risk_score.toFixed(1) : 'Unavailable'}
                      </TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge variant={inc.acknowledged ? 'moderate' : 'neutral'}>
                          {inc.acknowledged ? 'Ack' : 'No'}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge
                          variant={resolutionVariant(
                            inc.resolution_status,
                            inc.resolution_reason,
                            inc.ended_at,
                          )}
                        >
                          {formatIncidentResolutionLabel(
                            inc.resolution_status,
                            inc.resolution_reason,
                            inc.ended_at,
                          )}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => setSelectedIncident(inc)}
                        >
                          <Eye className="h-3.5 w-3.5 shrink-0" />
                          View
                        </Button>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          )}

          {totalPages > 1 && (
            <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-4 text-xs text-slate-600">
              <span>
                Showing {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, totalMatching)} of{' '}
                {totalMatching}
              </span>
              <div className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  <ChevronLeft className="h-4 w-4" />
                  Previous
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={page + 1 >= totalPages}
                  onClick={() => setPage((p) => p + 1)}
                >
                  Next
                  <ChevronRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Incident Detail Dialog (Read-Only) */}
      <Dialog
        open={Boolean(selectedIncident)}
        onOpenChange={(open) => {
          if (!open) setSelectedIncident(null)
        }}
      >
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <ShieldAlert className="h-5 w-5 text-blue-600" />
              {formatLabel(selectedIncident?.category)}
            </DialogTitle>
            <DialogDescription className="font-mono text-xs break-all">
              Incident ID: {selectedIncident?.incident_identifier}
            </DialogDescription>
          </DialogHeader>

          {selectedIncident && (
            <>
              <DialogBody className="space-y-3 text-xs text-slate-700">
                <div className="flex flex-wrap gap-2">
                  <Badge variant={severityVariant(selectedIncident.max_severity)}>
                    Peak: {formatLabel(selectedIncident.max_severity)}
                  </Badge>
                  <Badge variant="neutral">
                    Initial: {formatLabel(selectedIncident.initial_severity)}
                  </Badge>
                  <Badge
                    variant={resolutionVariant(
                      selectedIncident.resolution_status,
                      selectedIncident.resolution_reason,
                      selectedIncident.ended_at,
                    )}
                  >
                    Status:{' '}
                    {formatIncidentResolutionLabel(
                      selectedIncident.resolution_status,
                      selectedIncident.resolution_reason,
                      selectedIncident.ended_at,
                    )}
                  </Badge>
                  <Badge variant={selectedIncident.acknowledged ? 'moderate' : 'neutral'}>
                    {selectedIncident.acknowledged ? 'Acknowledged' : 'Unacknowledged'}
                  </Badge>
                </div>

                <div className="grid grid-cols-1 gap-2.5 rounded-xl border border-slate-200 bg-slate-50/80 p-3 sm:grid-cols-2">
                  <div>
                    <p className="text-slate-500">Started</p>
                    <p className="font-medium text-slate-900">
                      {formatDateTimeWithSeconds(selectedIncident.started_at)}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Ended</p>
                    <p className="font-medium text-slate-900">
                      {selectedIncident.ended_at
                        ? formatDateTimeWithSeconds(selectedIncident.ended_at)
                        : 'Not resolved / ongoing at session end'}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Duration</p>
                    <p className="font-medium text-slate-900">
                      {selectedIncident.duration_seconds.toFixed(1)}s
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Initial / Peak Risk</p>
                    <p className="font-medium text-slate-900">
                      {selectedIncident.initial_risk_score?.toFixed(1) ?? '—'} →{' '}
                      {selectedIncident.peak_risk_score?.toFixed(1) ?? '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Escalations / Notifications</p>
                    <p className="font-medium text-slate-900">
                      {selectedIncident.escalation_count} escalations ·{' '}
                      {selectedIncident.notification_count} alerts
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Availability</p>
                    <p className="font-medium text-slate-900">
                      {formatLabel(selectedIncident.monitoring_availability)}
                    </p>
                  </div>
                </div>

                {selectedIncident.supporting_risk_factors.length > 0 && (
                  <div>
                    <p className="mb-1.5 font-medium text-slate-700">Contributing Factors</p>
                    <div className="flex flex-wrap gap-1.5">
                      {selectedIncident.supporting_risk_factors.map((f) => (
                        <Badge key={f} variant="neutral">
                          {formatLabel(f)}
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}

                {selectedIncident.recommendation && (
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <p className="font-semibold text-slate-800">Guidance Shown</p>
                    <p className="mt-1 text-slate-600">{selectedIncident.recommendation}</p>
                  </div>
                )}
              </DialogBody>

              <DialogFooter className="justify-between text-xs">
                <Link
                  to={`/sessions/${encodeURIComponent(selectedIncident.monitoring_session_id)}`}
                  className="inline-flex items-center gap-1.5 font-semibold text-blue-600 hover:underline"
                >
                  Open Monitoring Session
                  <ExternalLink className="h-3.5 w-3.5" />
                </Link>
                <Button variant="outline" size="sm" onClick={() => setSelectedIncident(null)}>
                  Close
                </Button>
              </DialogFooter>
            </>
          )}
        </DialogContent>
      </Dialog>

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <span>
          Incident records are immutable historical logs preserved by the monitoring backend. Ending
          a session or acknowledging a live alert never marks an unresolved incident as resolved.
        </span>
      </div>
    </div>
  )
}
