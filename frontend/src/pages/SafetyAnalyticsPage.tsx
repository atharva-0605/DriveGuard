import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  AlertCircle,
  Clock,
  Coffee,
  Info,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  Tooltip,
  XAxis,
  YAxis,
  Area,
  AreaChart,
} from 'recharts'

import { analyticsApi, driversApi } from '@/api/endpoints'
import { AnalyticsFilterBar } from '@/components/analytics/AnalyticsFilterBar'
import { ChartContainer } from '@/components/common/ChartContainer'
import { PageHeader } from '@/components/common/PageHeader'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/input'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import {
  DEFAULT_DATE_RANGE,
  resolveUtcDateBounds,
  type DateRangeState,
} from '@/lib/dateFilters'
import { formatDateTime, formatDateTimeWithSeconds, formatDurationSec, formatLabel } from '@/lib/utils'

const RISK_COLORS: Record<string, string> = {
  Low: '#10B981',
  Moderate: '#F59E0B',
  High: '#F97316',
  Critical: '#EF4444',
  Unavailable: '#94A3B8',
}

export function SafetyAnalyticsPage() {
  const [driverId, setDriverId] = useState('')
  const [dateRange, setDateRange] = useState<DateRangeState>(DEFAULT_DATE_RANGE)

  const utcBounds = useMemo(() => resolveUtcDateBounds(dateRange), [dateRange])

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const overviewQuery = useQuery({
    queryKey: ['analytics', 'overview', driverId, utcBounds.start_from, utcBounds.start_to],
    queryFn: () =>
      analyticsApi.overview({
        driver_id: driverId || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
      }),
  })

  const sessionsQuery = useQuery({
    queryKey: ['analytics', 'sessions', 'analytics-feed', driverId, utcBounds.start_from, utcBounds.start_to],
    queryFn: () =>
      analyticsApi.sessions({
        driver_id: driverId || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
        sort_by: 'started_at',
        sort_dir: 'asc',
        limit: 200,
        offset: 0,
      }),
  })

  const restQuery = useQuery({
    queryKey: ['analytics', 'rest-history', driverId, utcBounds.start_from, utcBounds.start_to],
    queryFn: () =>
      analyticsApi.restHistory({
        driver_id: driverId || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
        limit: 100,
        offset: 0,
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

  const overview = overviewQuery.data
  const sessions = useMemo(() => sessionsQuery.data?.items ?? [], [sessionsQuery.data])
  const restRecords = restQuery.data ?? []

  // Non-overlapping availability decomposition:
  // Backend accumulates low/moderate/high/critical whenever a risk_score is present (including partial monitoring),
  // and accumulates unavailable_monitoring_duration only when risk_score is None.
  const scoredTotalSec = overview
    ? overview.low_risk_duration_sec +
      overview.moderate_risk_duration_sec +
      overview.high_risk_duration_sec +
      overview.critical_risk_duration_sec
    : 0
  const unavailableSec = overview ? overview.unavailable_monitoring_duration_sec : 0
  const accountedCoverageSec = scoredTotalSec + unavailableSec
  const validCoveragePct =
    accountedCoverageSec > 0 ? Math.round((scoredTotalSec / accountedCoverageSec) * 1000) / 10 : null

  const totalIncidents = overview
    ? Object.values(overview.incident_counts_by_category).reduce((a, b) => a + b, 0)
    : 0

  // 1. Risk distribution donut data (scored levels + unavailable, never double-counting partial)
  const riskDonutData = overview
    ? [
        { name: 'Low', value: Math.round(overview.low_risk_duration_sec * 10) / 10 },
        { name: 'Moderate', value: Math.round(overview.moderate_risk_duration_sec * 10) / 10 },
        { name: 'High', value: Math.round(overview.high_risk_duration_sec * 10) / 10 },
        { name: 'Critical', value: Math.round(overview.critical_risk_duration_sec * 10) / 10 },
        ...(overview.unavailable_monitoring_duration_sec > 0
          ? [
              {
                name: 'Unavailable',
                value: Math.round(overview.unavailable_monitoring_duration_sec * 10) / 10,
              },
            ]
          : []),
      ].filter((d) => d.value > 0)
    : []

  // 2 & 4 & 6. Per-session chronological points (honest nulls kept via connectNulls={false})
  const sessionTimelineData = useMemo(
    () =>
      sessions.map((s, idx) => ({
        indexLabel: `#${idx + 1}`,
        dateLabel: formatDateTime(s.started_at),
        sessionId: s.id,
        avgRisk: s.average_risk_score,
        maxRisk: s.maximum_risk_score,
        durationMin: Math.round((s.duration_seconds / 60) * 100) / 100,
        durationSec: Math.round(s.duration_seconds * 10) / 10,
        lowSec: Math.round(s.low_risk_duration * 10) / 10,
        moderateSec: Math.round(s.moderate_risk_duration * 10) / 10,
        highSec: Math.round(s.high_risk_duration * 10) / 10,
        criticalSec: Math.round(s.critical_risk_duration * 10) / 10,
        unavailableSec: Math.round(s.unavailable_monitoring_duration * 10) / 10,
        incidents: s.total_incidents,
      })),
    [sessions],
  )

  // 3. Incidents by category bar data
  const categoryBarData = useMemo(() => {
    if (!overview) return []
    return Object.entries(overview.incident_counts_by_category)
      .map(([category, count]) => ({
        category: formatLabel(category),
        rawCategory: category,
        count,
      }))
      .sort((a, b) => b.count - a.count)
  }, [overview])

  const anyError = overviewQuery.isError || sessionsQuery.isError || restQuery.isError
  const isFetching = overviewQuery.isFetching || sessionsQuery.isFetching || restQuery.isFetching

  const handleRefresh = () => {
    void overviewQuery.refetch()
    void sessionsQuery.refetch()
    void restQuery.refetch()
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Safety Analytics"
        description="Historical fatigue, attention, phone-activity risk trends, monitoring availability, and rest recommendations derived from persisted SQLite sessions."
      />

      <AnalyticsFilterBar
        drivers={drivers}
        driverId={driverId}
        onDriverChange={setDriverId}
        dateRange={dateRange}
        onDateRangeChange={setDateRange}
        onReset={() => {
          setDriverId('')
          setDateRange(DEFAULT_DATE_RANGE)
        }}
        onRefresh={handleRefresh}
        isFetching={isFetching}
      />

      {anyError && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 p-4 text-xs text-red-700"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>Unable to load one or more analytics endpoints. Please check backend health or sign in again.</span>
        </div>
      )}

      {/* Summary Metric Cards */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-medium text-slate-500">Monitoring Sessions</CardTitle>
            <Activity className="h-4 w-4 text-blue-600" />
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-20" />
            ) : (
              <div className="text-2xl font-bold text-slate-900">{overview?.total_sessions ?? 0}</div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              {sessionsQuery.data && sessionsQuery.data.total != null && sessionsQuery.data.total > 200
                ? `Charts show latest 200 of ${sessionsQuery.data.total} matching sessions`
                : 'Matching current filters'}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-medium text-slate-500">Monitored Duration</CardTitle>
            <Clock className="h-4 w-4 text-indigo-600" />
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-24" />
            ) : (
              <div className="text-2xl font-bold text-slate-900">
                {formatDurationSec(overview?.total_monitoring_duration_sec ?? 0)}
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              {validCoveragePct != null
                ? `${validCoveragePct}% scored coverage (${overview?.valid_risk_observation_count ?? 0} valid obs.)`
                : 'No scored coverage recorded'}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-medium text-slate-500">Average / Peak Valid Risk</CardTitle>
            <TrendingUp className="h-4 w-4 text-blue-600" />
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-28" />
            ) : (
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-bold text-slate-900">
                  {overview?.average_valid_risk_score != null
                    ? overview.average_valid_risk_score.toFixed(1)
                    : '—'}
                </span>
                <span className="text-xs text-slate-500">
                  / peak{' '}
                  {overview?.maximum_valid_risk_score != null
                    ? overview.maximum_valid_risk_score.toFixed(1)
                    : '—'}
                </span>
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              {overview?.partial_risk_observation_count ?? 0} partial-sensor observations
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-medium text-slate-500">
              Incidents &amp; Rest Prompts
            </CardTitle>
            <ShieldAlert className="h-4 w-4 text-orange-600" />
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading || restQuery.isLoading ? (
              <Skeleton className="h-8 w-24" />
            ) : (
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-bold text-slate-900">{totalIncidents}</span>
                <span className="text-xs text-slate-500">
                  incidents · {restRecords.length} rest prompts
                </span>
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              <Link to="/incidents" className="text-blue-600 hover:underline">
                Inspect full incident log
              </Link>
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Charts Grid Row 1 */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="min-w-0 lg:col-span-5">
          <CardHeader>
            <CardTitle>Risk Distribution Donut</CardTitle>
            <CardDescription>
              Cumulative duration by risk tier (plus unavailable tracking periods)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={260}
              isLoading={overviewQuery.isLoading}
              isError={overviewQuery.isError}
              isEmpty={riskDonutData.length === 0}
              emptyTitle="No risk duration recorded"
              emptyDetail="No valid or unavailable monitoring durations match the current filter criteria."
            >
              <PieChart>
                <Pie
                  data={riskDonutData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={52}
                  outerRadius={80}
                  paddingAngle={2}
                >
                  {riskDonutData.map((entry) => (
                    <Cell key={entry.name} fill={RISK_COLORS[entry.name] ?? '#64748B'} />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(val) => [formatDurationSec(Number(val ?? 0)), 'Duration']}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '6px' }} />
              </PieChart>
            </ChartContainer>
          </CardContent>
        </Card>

        <Card className="min-w-0 lg:col-span-7">
          <CardHeader>
            <CardTitle>Historical Risk Trend</CardTitle>
            <CardDescription>
              Session average and peak valid heuristic risk scores chronologically (gaps stay blank)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={260}
              isLoading={sessionsQuery.isLoading}
              isError={sessionsQuery.isError}
              isEmpty={sessionTimelineData.length === 0}
              emptyTitle="No session trend available"
              emptyDetail="Run at least one authenticated monitoring session to plot historical risk scores."
            >
              <LineChart
                data={sessionTimelineData}
                margin={{ top: 8, right: 20, left: 0, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="dateLabel"
                  minTickGap={24}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  width={36}
                  domain={[0, 100]}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '6px' }} />
                <Line
                  type="monotone"
                  dataKey="avgRisk"
                  name="Avg Valid Risk"
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  dot={{ r: 3.5 }}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="maxRisk"
                  name="Peak Valid Risk"
                  stroke="#6366F1"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  dot={{ r: 3 }}
                  connectNulls={false}
                />
              </LineChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      {/* Charts Grid Row 2 */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="min-w-0 lg:col-span-6">
          <CardHeader>
            <CardTitle>Safety Incidents by Category</CardTitle>
            <CardDescription>Unique persisted incident episodes matching active filters</CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={260}
              isLoading={overviewQuery.isLoading}
              isError={overviewQuery.isError}
              isEmpty={categoryBarData.length === 0}
              emptyTitle="No safety incidents recorded"
              emptyDetail="No safety or monitoring-integrity incidents were logged in the selected filter range."
            >
              <BarChart
                data={categoryBarData}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 4, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis
                  type="category"
                  dataKey="category"
                  width={195}
                  tick={{ fontSize: 11, fill: '#334155' }}
                  tickFormatter={(val: string) =>
                    val.length > 34 ? `${val.slice(0, 33)}…` : val
                  }
                />
                <Tooltip
                  formatter={(value) => [String(value ?? 0), 'Incidents']}
                  labelFormatter={(label) => String(label ?? '')}
                />
                <Bar dataKey="count" name="Incidents" fill="#2563EB" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ChartContainer>
          </CardContent>
        </Card>

        <Card className="min-w-0 lg:col-span-6">
          <CardHeader>
            <CardTitle>Monitoring Duration Over Time</CardTitle>
            <CardDescription>Minutes monitored per chronological session</CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={260}
              isLoading={sessionsQuery.isLoading}
              isError={sessionsQuery.isError}
              isEmpty={sessionTimelineData.length === 0}
              emptyTitle="No session duration timeline"
              emptyDetail="Recorded monitoring session durations will populate here chronologically."
            >
              <AreaChart
                data={sessionTimelineData}
                margin={{ top: 8, right: 20, left: 0, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="dateLabel"
                  minTickGap={24}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  width={42}
                  unit="m"
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(val) => [`${String(val ?? 0)} min`, 'Duration']}
                />
                <Area
                  type="monotone"
                  dataKey="durationMin"
                  name="Duration (min)"
                  stroke="#6366F1"
                  fill="#E0E7FF"
                  strokeWidth={2}
                />
              </AreaChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      {/* Rest Recommendation History */}
      <Card>
        <CardHeader className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Coffee className="h-4 w-4 text-amber-600" />
              Rest Recommendation History
            </CardTitle>
            <CardDescription>
              Recorded rest alerts and self-reported breaks (break reporting does not verify
              physiological recovery or fitness to drive)
            </CardDescription>
          </div>
          <Badge variant="neutral">{restRecords.length} Records</Badge>
        </CardHeader>
        <CardContent>
          {restQuery.isLoading ? (
            <div className="space-y-2">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
            </div>
          ) : restRecords.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500">
              No rest recommendations recorded for the active driver/date filter.
            </div>
          ) : (
            <Table className="min-w-[920px]">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="min-w-[165px]">Recommended At</TableHead>
                  <TableHead className="min-w-[140px]">Driver</TableHead>
                  <TableHead className="min-w-[130px]">Session</TableHead>
                  <TableHead className="min-w-[220px]">Triggering Reason</TableHead>
                  <TableHead className="min-w-[115px]">Status</TableHead>
                  <TableHead className="min-w-[145px]">Break Reported</TableHead>
                  <TableHead className="min-w-[145px]">Reassessment Due</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {restRecords.map((rec, i) => {
                  const drv = driverByPk.get(rec.driver_pk)
                  return (
                    <TableRow key={`${rec.monitoring_session_id}-${rec.recommended_at}-${i}`}>
                      <TableCell className="whitespace-nowrap font-medium text-slate-800 tabular-nums">
                        {formatDateTimeWithSeconds(rec.recommended_at)}
                      </TableCell>
                      <TableCell className="text-slate-700">
                        {drv ? `${drv.name} (${drv.id})` : `Driver #${rec.driver_pk}`}
                      </TableCell>
                      <TableCell className="whitespace-nowrap font-mono">
                        <Link
                          to={`/sessions/${encodeURIComponent(rec.monitoring_session_id)}`}
                          title={rec.monitoring_session_id}
                          className="text-blue-600 hover:underline"
                        >
                          {rec.monitoring_session_id.slice(0, 14)}…
                        </Link>
                      </TableCell>
                      <TableCell className="text-slate-700">{rec.recommendation_reason}</TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge variant={rec.break_reported_at ? 'low' : 'moderate'}>
                          {formatLabel(rec.recommendation_status)}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-600 tabular-nums">
                        {rec.break_reported_at
                          ? formatDateTimeWithSeconds(rec.break_reported_at)
                          : 'Not reported'}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-600 tabular-nums">
                        {rec.reassessment_required_at
                          ? formatDateTimeWithSeconds(rec.reassessment_required_at)
                          : '—'}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <span>
          All risk scores reflect prototype heuristic indices (0–100), not calibrated accident
          probabilities. Missing or unavailable camera periods are preserved distinctly and never
          interpolated as safe driving.
        </span>
      </div>
    </div>
  )
}
