import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  ArrowRight,
  BarChart3,
  Clock,
  Gamepad2,
  ShieldAlert,
  SlidersHorizontal,
  TrendingUp,
  UserCheck,
  Users,
  Video,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { analyticsApi, driversApi, healthApi, monitoringApi } from '@/api/endpoints'
import { ChartContainer } from '@/components/common/ChartContainer'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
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
import { useAuth } from '@/context/AuthContext'
import { formatDateTime, formatDurationSec, formatLabel } from '@/lib/utils'

function riskBadgeVariant(score: number | null) {
  if (score == null) return 'neutral' as const
  if (score < 25) return 'low' as const
  if (score < 50) return 'moderate' as const
  if (score < 75) return 'high' as const
  return 'critical' as const
}

function riskTextColorClass(score: number | null) {
  if (score == null) return 'text-slate-400'
  if (score < 25) return 'text-emerald-600'
  if (score < 50) return 'text-amber-600'
  if (score < 75) return 'text-orange-600'
  return 'text-red-600'
}

export function OverviewPage() {
  const { user } = useAuth()

  const overviewQuery = useQuery({
    queryKey: ['analytics', 'overview'],
    queryFn: () => analyticsApi.overview(),
  })

  const sessionsQuery = useQuery({
    queryKey: ['analytics', 'sessions', 'recent'],
    queryFn: () => analyticsApi.sessions({ limit: 5, offset: 0 }),
  })

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const readinessQuery = useQuery({
    queryKey: ['health', 'readiness'],
    queryFn: () => healthApi.getReadiness(),
    refetchInterval: 15_000,
  })

  const monitoringStatusQuery = useQuery({
    queryKey: ['monitoring', 'status'],
    queryFn: () => monitoringApi.status(),
    refetchInterval: 8_000,
  })

  const overview = overviewQuery.data
  const sessions = sessionsQuery.data?.items ?? []
  const drivers = driversQuery.data ?? []
  const readiness = readinessQuery.data
  const activeMonitoring = monitoringStatusQuery.data

  const totalIncidents = overview
    ? Object.values(overview.incident_counts_by_category).reduce((acc, v) => acc + v, 0)
    : 0

  const riskChartData = overview
    ? [
        { name: 'Low', seconds: Math.round(overview.low_risk_duration_sec), color: '#10B981' },
        { name: 'Moderate', seconds: Math.round(overview.moderate_risk_duration_sec), color: '#F59E0B' },
        { name: 'High', seconds: Math.round(overview.high_risk_duration_sec), color: '#F97316' },
        { name: 'Critical', seconds: Math.round(overview.critical_risk_duration_sec), color: '#EF4444' },
      ]
    : []

  const hasRiskDurationData = riskChartData.some((item) => item.seconds > 0)

  return (
    <div className="space-y-6">
      <Card className="sd-accent-surface border-blue-200 shadow-sm">
        <CardContent className="flex flex-col gap-4 p-5 sm:p-6 xl:flex-row xl:items-center xl:justify-between">
          <div className="min-w-0 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="primary" className="shrink-0 whitespace-nowrap">
                DriveGuard Overview
              </Badge>
              {activeMonitoring?.active ? (
                <Badge variant="low" className="shrink-0 whitespace-nowrap">
                  Live session active ({activeMonitoring.driver_identifier})
                </Badge>
              ) : (
                <Badge variant="neutral" className="shrink-0 whitespace-nowrap">
                  Camera: {readiness?.camera_status ? formatLabel(readiness.camera_status) : 'Idle'}
                </Badge>
              )}
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900">
              Welcome back, {user?.full_name ?? 'Driver'}
            </h2>
            <p className="max-w-2xl text-sm leading-relaxed text-slate-600">
              Launch live webcam monitoring, manage enrolled driver profiles, calibrate personal
              baselines, or inspect recorded safety sessions.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-2 xl:flex-nowrap">
            <Button variant="brand" size="sm" asChild className="whitespace-nowrap">
              <Link to="/monitoring">
                <Video className="h-4 w-4" />
                {activeMonitoring?.active ? 'Resume Monitoring' : 'Start Monitoring'}
              </Link>
            </Button>
            <Button variant="outline" size="sm" asChild className="bg-white whitespace-nowrap">
              <Link to="/drivers">
                <UserCheck className="h-4 w-4" />
                Drivers
              </Link>
            </Button>
            <Button variant="outline" size="sm" asChild className="bg-white whitespace-nowrap">
              <Link to="/calibration">
                <SlidersHorizontal className="h-4 w-4" />
                Calibration
              </Link>
            </Button>
            {!activeMonitoring?.active && (
              <Button variant="outline" size="sm" asChild className="bg-white whitespace-nowrap">
                <Link to="/rest-activity">
                  <Gamepad2 className="h-4 w-4 text-indigo-600" />
                  Snake Break
                </Link>
              </Button>
            )}
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        <Card className="transition-all duration-150 hover:border-blue-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Total Monitoring Sessions
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-blue-100 bg-blue-50 text-blue-600">
              <Activity className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-20" />
            ) : (
              <div className="text-3xl font-bold tabular-nums tracking-tight text-slate-900">
                {overview?.total_sessions ?? 0}
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">Recorded sessions across owned drivers</p>
          </CardContent>
        </Card>

        <Card className="transition-all duration-150 hover:border-indigo-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Total Monitored Time
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-100 bg-indigo-50 text-indigo-600">
              <Clock className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-24" />
            ) : (
              <div className="text-3xl font-bold tabular-nums tracking-tight text-slate-900">
                {formatDurationSec(overview?.total_monitoring_duration_sec ?? 0)}
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              {overview?.valid_risk_observation_count ?? 0} valid risk observations
            </p>
          </CardContent>
        </Card>

        <Card className="transition-all duration-150 hover:border-sky-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Average / Peak Valid Risk
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-sky-100 bg-sky-50 text-sky-600">
              <TrendingUp className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-28" />
            ) : (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <span className="block text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    Average
                  </span>
                  <span
                    className={`text-2xl font-bold tabular-nums tracking-tight ${riskTextColorClass(
                      overview?.average_valid_risk_score ?? null,
                    )}`}
                  >
                    {overview?.average_valid_risk_score != null
                      ? overview.average_valid_risk_score.toFixed(1)
                      : '—'}
                  </span>
                </div>
                <div className="border-l border-slate-200 pl-3">
                  <span className="block text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    Peak
                  </span>
                  <span
                    className={`text-2xl font-bold tabular-nums tracking-tight ${riskTextColorClass(
                      overview?.maximum_valid_risk_score ?? null,
                    )}`}
                  >
                    {overview?.maximum_valid_risk_score != null
                      ? overview.maximum_valid_risk_score.toFixed(1)
                      : '—'}
                  </span>
                </div>
              </div>
            )}
            <p className="mt-1.5 text-xs text-slate-500">Heuristic prototype risk index (0–100)</p>
          </CardContent>
        </Card>

        <Card className="transition-all duration-150 hover:border-orange-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Recorded Safety Incidents
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-orange-100 bg-orange-50 text-orange-600">
              <ShieldAlert className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {overviewQuery.isLoading ? (
              <Skeleton className="h-8 w-20" />
            ) : (
              <div className="text-3xl font-bold tabular-nums tracking-tight text-slate-900">
                {totalIncidents}
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">Unique recorded safety incidents</p>
          </CardContent>
        </Card>

        <Card className="transition-all duration-150 hover:border-emerald-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Registered Driver Profiles
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-100 bg-emerald-50 text-emerald-600">
              <Users className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {driversQuery.isLoading ? (
              <Skeleton className="h-8 w-16" />
            ) : (
              <div className="text-3xl font-bold tabular-nums tracking-tight text-slate-900">
                {drivers.length}
              </div>
            )}
            <p className="mt-1 text-xs text-slate-500">
              {drivers.filter((d) => d.local_biometric_present).length} with enrolled facial profile
            </p>
          </CardContent>
        </Card>

        <Card className="transition-all duration-150 hover:border-blue-200 hover:shadow-md">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Backend &amp; Camera Status
            </CardTitle>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-blue-100 bg-blue-50 text-blue-600">
              <UserCheck className="h-4 w-4" />
            </div>
          </CardHeader>
          <CardContent>
            {readinessQuery.isLoading ? (
              <Skeleton className="h-8 w-24" />
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant={readiness?.ready ? 'low' : 'critical'}>
                  {readiness?.ready ? 'System Ready' : 'Check Backend'}
                </Badge>
                <span className="text-xs font-medium text-slate-600">
                  Camera: {formatLabel(readiness?.camera_status ?? 'idle')}
                </span>
              </div>
            )}
            <p className="mt-2 text-xs text-slate-500">
              Runtime: {formatLabel(readiness?.runtime_mode ?? 'idle')} · Local database connected
            </p>
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="min-w-0 lg:col-span-7">
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">Recent Monitoring Sessions</CardTitle>
              <CardDescription>Latest completed and interrupted driving sessions</CardDescription>
            </div>
            <Button variant="ghost" size="sm" asChild>
              <Link to="/sessions">
                View All
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </Button>
          </CardHeader>
          <CardContent>
            {sessionsQuery.isLoading ? (
              <div className="space-y-3">
                <Skeleton className="h-11 w-full" />
                <Skeleton className="h-11 w-full" />
                <Skeleton className="h-11 w-full" />
              </div>
            ) : sessions.length === 0 ? (
              <div className="flex min-h-[210px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center">
                <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl border border-blue-100 bg-white text-blue-600 shadow-xs">
                  <Clock className="h-5 w-5" />
                </div>
                <p className="text-sm font-semibold text-slate-800">
                  No monitoring sessions recorded yet
                </p>
                <p className="mt-1 max-w-sm text-xs leading-relaxed text-slate-500">
                  Complete biometric authentication on Live Monitoring to record your first driving
                  session.
                </p>
                <Button variant="outline" size="sm" className="mt-4 bg-white" asChild>
                  <Link to="/monitoring">Go to Live Monitoring</Link>
                </Button>
              </div>
            ) : (
              <Table className="min-w-[540px]">
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead className="px-3">Started</TableHead>
                    <TableHead className="px-3">Duration</TableHead>
                    <TableHead className="px-3">Status</TableHead>
                    <TableHead className="px-3">Avg / Peak Risk</TableHead>
                    <TableHead className="px-3 text-right">Incidents</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {sessions.map((session) => (
                    <TableRow key={session.id}>
                      <TableCell className="whitespace-nowrap px-3 font-medium text-slate-800">
                        <Link
                          to={`/sessions/${encodeURIComponent(session.id)}`}
                          className="text-blue-600 hover:underline"
                        >
                          {formatDateTime(session.started_at)}
                        </Link>
                      </TableCell>
                      <TableCell className="whitespace-nowrap px-3 text-slate-600 tabular-nums">
                        {formatDurationSec(session.duration_seconds)}
                      </TableCell>
                      <TableCell className="whitespace-nowrap px-3">
                        <Badge
                          variant={
                            session.session_status.toUpperCase() === 'COMPLETED'
                              ? 'low'
                              : session.session_status.toUpperCase() === 'ACTIVE'
                                ? 'primary'
                                : 'moderate'
                          }
                        >
                          {formatLabel(session.session_status)}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap px-3">
                        {session.average_risk_score != null || session.maximum_risk_score != null ? (
                          <div className="flex items-center gap-1.5">
                            <Badge variant={riskBadgeVariant(session.average_risk_score)}>
                              Avg {session.average_risk_score != null ? session.average_risk_score.toFixed(1) : '—'}
                            </Badge>
                            <Badge variant={riskBadgeVariant(session.maximum_risk_score)}>
                              Peak {session.maximum_risk_score != null ? session.maximum_risk_score.toFixed(1) : '—'}
                            </Badge>
                          </div>
                        ) : (
                          <Badge variant="neutral">Unavailable</Badge>
                        )}
                      </TableCell>
                      <TableCell className="whitespace-nowrap px-3 text-right text-slate-700 tabular-nums">
                        {session.total_incidents}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0 lg:col-span-5">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <BarChart3 className="h-4 w-4 text-blue-600" />
              Risk Duration Breakdown
            </CardTitle>
            <CardDescription>
              Cumulative seconds spent in each heuristic risk tier
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={210}
              isLoading={overviewQuery.isLoading}
              isError={overviewQuery.isError}
              isEmpty={!hasRiskDurationData}
              emptyTitle="No risk timeline recorded yet"
              emptyDetail="Durations across Low, Moderate, High, and Critical bands will populate here after your first session."
            >
              <BarChart data={riskChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 12, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  axisLine={false}
                  tickLine={false}
                  unit="s"
                />
                <Tooltip
                  formatter={(value) => [`${String(value ?? 0)}s`, 'Duration']}
                  contentStyle={{
                    borderRadius: '10px',
                    borderColor: '#E2E8F0',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="seconds" radius={[6, 6, 0, 0]}>
                  {riskChartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
