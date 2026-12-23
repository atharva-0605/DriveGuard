import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowLeft,
  Bell,
  ChevronLeft,
  ChevronRight,
  Coffee,
  Copy,
  Download,
  Loader2,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { ApiError } from '@/api/client'
import { analyticsApi, driversApi } from '@/api/endpoints'
import { ChartContainer } from '@/components/common/ChartContainer'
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
import { Skeleton } from '@/components/ui/input'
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
  formatDateTimeWithSeconds,
  formatDurationSec,
  formatIncidentResolutionLabel,
  formatLabel,
} from '@/lib/utils'

function severityVariant(sev: string) {
  const s = sev.toLowerCase()
  if (s === 'critical') return 'critical' as const
  if (s === 'high') return 'high' as const
  if (s === 'warning') return 'moderate' as const
  return 'primary' as const
}

export function SessionDetailPage() {
  const { sessionId = '' } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [deleteOpen, setDeleteOpen] = useState(false)
  const [deleteConfirmed, setDeleteConfirmed] = useState(false)
  const [alertEventTypeFilter, setAlertEventTypeFilter] = useState('')
  const [alertEventSeverityFilter, setAlertEventSeverityFilter] = useState('')
  const [alertPage, setAlertPage] = useState(0)

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  const detailQuery = useQuery({
    queryKey: ['analytics', 'session-detail', sessionId],
    queryFn: () => analyticsApi.sessionDetail(sessionId),
    enabled: Boolean(sessionId),
  })

  const deleteMutation = useMutation({
    mutationFn: () => analyticsApi.deleteSession(sessionId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['analytics'] })
      pushToast({
        title: 'Session deleted',
        description: `Deleted session ${sessionId}.`,
        tone: 'success',
      })
      navigate('/sessions', { replace: true })
    },
    onError: (err) => {
      pushToast({
        title: 'Delete failed',
        description: err instanceof ApiError ? err.message : 'Unable to delete session.',
        tone: 'error',
      })
    },
  })

  const detail = detailQuery.data
  const driverInfo = useMemo(() => {
    if (!detail || !driversQuery.data) return null
    return driversQuery.data.find((d) => d.id === detail.session.driver_pk) ?? null
  }, [detail, driversQuery.data])

  const timelinePoints = useMemo(() => {
    if (!detail) return []
    return detail.risk_snapshots.map((snap) => ({
      timeLabel: new Date(snap.observed_at).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      overall: snap.risk_score,
      fatigue: snap.fatigue_component_score,
      attention: snap.attention_component_score,
      phone: snap.phone_activity_component_score,
      availability: snap.monitoring_availability,
      isPartial: snap.is_partial_score,
    }))
  }, [detail])

  if (detailQuery.isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-72 w-full" />
      </div>
    )
  }

  if (detailQuery.isError || !detail) {
    return (
      <Card>
        <CardContent className="flex flex-col items-center justify-center p-10 text-center">
          <p className="text-base font-semibold text-slate-900">Monitoring session not found</p>
          <p className="mt-1 text-xs text-slate-500">
            The session may have been deleted or belongs to another account.
          </p>
          <Button variant="outline" className="mt-4" asChild>
            <Link to="/sessions">
              <ArrowLeft className="h-4 w-4" />
              Back to Session History
            </Link>
          </Button>
        </CardContent>
      </Card>
    )
  }

  const sess = detail.session
  const scoredTotal =
    sess.low_risk_duration +
    sess.moderate_risk_duration +
    sess.high_risk_duration +
    sess.critical_risk_duration
  const partialDur = Math.min(scoredTotal, sess.partial_monitoring_duration)
  const fullValidDur = Math.max(0, scoredTotal - partialDur)

  const filteredAlertEvents = detail.alert_events.filter((evt) => {
    if (
      alertEventTypeFilter &&
      evt.event_type.toLowerCase() !== alertEventTypeFilter.toLowerCase()
    ) {
      return false
    }
    if (
      alertEventSeverityFilter &&
      evt.severity.toLowerCase() !== alertEventSeverityFilter.toLowerCase()
    ) {
      return false
    }
    return true
  })
  const ALERT_PAGE_SIZE = 15
  const totalAlertPages = Math.max(1, Math.ceil(filteredAlertEvents.length / ALERT_PAGE_SIZE))
  const safeAlertPage = Math.min(alertPage, totalAlertPages - 1)
  const pagedAlertEvents = filteredAlertEvents.slice(
    safeAlertPage * ALERT_PAGE_SIZE,
    (safeAlertPage + 1) * ALERT_PAGE_SIZE,
  )

  const handleExportRiskHistory = () => {
    if (detail.risk_snapshots.length === 0) return
    downloadCsvFile(`driveguard-risk-history-${sess.id}.csv`, detail.risk_snapshots, [
      { header: 'observed_at_utc', value: (r) => r.observed_at },
      { header: 'risk_score', value: (r) => r.risk_score ?? 'UNAVAILABLE' },
      { header: 'risk_level', value: (r) => r.risk_level ?? 'UNAVAILABLE' },
      { header: 'monitoring_availability', value: (r) => r.monitoring_availability },
      { header: 'is_partial_score', value: (r) => r.is_partial_score },
      { header: 'fatigue_component', value: (r) => r.fatigue_component_score ?? '' },
      { header: 'attention_component', value: (r) => r.attention_component_score ?? '' },
      { header: 'phone_component', value: (r) => r.phone_activity_component_score ?? '' },
      { header: 'risk_trend', value: (r) => r.risk_trend },
      { header: 'dominant_factors', value: (r) => r.dominant_risk_factors.join('; ') },
    ])
    pushToast({
      title: 'Risk history exported',
      description: `Exported all ${detail.risk_snapshots.length} persisted snapshots for this session.`,
      tone: 'info',
    })
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <Button variant="outline" size="sm" asChild>
            <Link to="/sessions">
              <ArrowLeft className="h-4 w-4" />
              Back
            </Link>
          </Button>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-bold text-slate-900">Session Details</h2>
              <Badge
                variant={
                  sess.session_status === 'COMPLETED'
                    ? 'low'
                    : sess.session_status === 'ACTIVE'
                      ? 'primary'
                      : 'moderate'
                }
              >
                {formatLabel(sess.session_status)}
              </Badge>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-xs text-slate-500">
              <span>{sess.id}</span>
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(sess.id)
                  pushToast({ title: 'Session ID copied', description: sess.id, tone: 'info' })
                }}
                className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                aria-label="Copy session ID"
                title="Copy full session ID"
              >
                <Copy className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={detail.risk_snapshots.length === 0}
            onClick={handleExportRiskHistory}
          >
            <Download className="h-4 w-4" />
            Export Risk History CSV ({detail.risk_snapshots.length})
          </Button>
          <Button
            variant="destructive"
            size="sm"
            disabled={sess.session_status.toUpperCase() === 'ACTIVE'}
            onClick={() => {
              setDeleteConfirmed(false)
              setDeleteOpen(true)
            }}
          >
            <Trash2 className="h-4 w-4" />
            Delete Session
          </Button>
        </div>
      </div>

      {/* Metadata & Summary Strip */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-slate-500">Driver &amp; Auth</CardTitle>
          </CardHeader>
          <CardContent className="text-xs space-y-1">
            <p className="text-sm font-semibold text-slate-900">
              {driverInfo
                ? `${driverInfo.display_name} (${driverInfo.driver_identifier})`
                : `Driver #${sess.driver_pk}`}
            </p>
            <p className="text-slate-500">
              Biometric Auth: {formatLabel(sess.driver_authentication_status)}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-slate-500">Timing &amp; Outcome</CardTitle>
          </CardHeader>
          <CardContent className="text-xs space-y-1">
            <p className="text-sm font-semibold text-slate-900">
              {formatDurationSec(sess.duration_seconds)}
            </p>
            <p className="text-slate-500">
              {formatDateTimeWithSeconds(sess.started_at)} →{' '}
              {sess.ended_at ? formatDateTimeWithSeconds(sess.ended_at) : 'End not recorded'}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-slate-500">Risk Summary</CardTitle>
          </CardHeader>
          <CardContent className="text-xs space-y-1">
            <p className="text-sm font-semibold text-slate-900">
              {sess.average_risk_score != null ? sess.average_risk_score.toFixed(1) : '—'} avg ·{' '}
              {sess.maximum_risk_score != null ? sess.maximum_risk_score.toFixed(1) : '—'} peak
            </p>
            <p className="text-slate-500">
              {sess.valid_risk_observation_count} valid · {sess.partial_risk_observation_count}{' '}
              partial obs.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-slate-500">Counts (Distinct)</CardTitle>
          </CardHeader>
          <CardContent className="text-xs space-y-1">
            <p className="text-sm font-semibold text-slate-900">
              {detail.incidents.length} Incidents · {detail.alert_events.length} Alert Events
            </p>
            <p className="text-slate-500">
              {sess.total_alerts} unique alerts · {detail.rest_recommendations.length} rest prompts
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Risk Timeline & Breakdown */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="min-w-0 lg:col-span-8">
          <CardHeader>
            <CardTitle>Session Risk &amp; Component Timeline</CardTitle>
            <CardDescription>
              Persisted RiskSnapshot trajectory (unavailable intervals remain unplotted)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              height={280}
              isEmpty={timelinePoints.length === 0}
              emptyTitle="No risk timeline recorded"
              emptyDetail="No periodic or transition risk snapshots were recorded for this session."
            >
              <LineChart data={timelinePoints} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="timeLabel" tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#64748B' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="overall"
                  name="Overall Risk"
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="fatigue"
                  name="Fatigue"
                  stroke="#F59E0B"
                  strokeWidth={1.5}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="attention"
                  name="Attention"
                  stroke="#6366F1"
                  strokeWidth={1.5}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="phone"
                  name="Phone"
                  stroke="#EF4444"
                  strokeWidth={1.5}
                  dot={false}
                  connectNulls={false}
                />
              </LineChart>
            </ChartContainer>
          </CardContent>
        </Card>

        <Card className="min-w-0 lg:col-span-4">
          <CardHeader>
            <CardTitle>Coverage &amp; Level Durations</CardTitle>
            <CardDescription>Termination: {formatLabel(sess.termination_reason || 'None')}</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="space-y-1.5 rounded-xl border border-slate-100 bg-slate-50/70 p-3">
              <p className="font-semibold text-slate-700">Risk Tiers</p>
              <div className="flex items-center justify-between gap-3"><span>Low</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(sess.low_risk_duration)}</span></div>
              <div className="flex items-center justify-between gap-3"><span>Moderate</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(sess.moderate_risk_duration)}</span></div>
              <div className="flex items-center justify-between gap-3"><span>High</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(sess.high_risk_duration)}</span></div>
              <div className="flex items-center justify-between gap-3"><span>Critical</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(sess.critical_risk_duration)}</span></div>
            </div>
            <div className="space-y-1.5 rounded-xl border border-slate-100 bg-slate-50/70 p-3">
              <p className="font-semibold text-slate-700">Monitoring Availability (Non-overlapping)</p>
              <div className="flex items-center justify-between gap-3"><span>Full Valid</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(fullValidDur)}</span></div>
              <div className="flex items-center justify-between gap-3"><span>Partial Monitoring</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(partialDur)}</span></div>
              <div className="flex items-center justify-between gap-3"><span>Unavailable</span><span className="shrink-0 font-medium tabular-nums">{formatDurationSec(sess.unavailable_monitoring_duration)}</span></div>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Rest Recommendations (Compact Full-Width Section — No Empty Side Void) */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <Coffee className="h-4 w-4 text-amber-600" />
            Rest Recommendations ({detail.rest_recommendations.length})
          </CardTitle>
        </CardHeader>
        <CardContent>
          {detail.rest_recommendations.length === 0 ? (
            <p className="text-xs text-slate-500">
              No rest recommendations were issued during this session.
            </p>
          ) : (
            <div
              className={
                detail.rest_recommendations.length === 1
                  ? 'grid grid-cols-1 gap-3 text-xs'
                  : detail.rest_recommendations.length === 2
                    ? 'grid grid-cols-1 gap-3 text-xs md:grid-cols-2'
                    : 'grid grid-cols-1 gap-3 text-xs md:grid-cols-2 xl:grid-cols-3'
              }
            >
              {detail.rest_recommendations.map((rec, i) => (
                <div
                  key={i}
                  className="flex flex-col justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5"
                >
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-slate-800">
                        {formatDateTimeWithSeconds(rec.recommended_at)}
                      </span>
                      <Badge variant={rec.break_reported_at ? 'low' : 'moderate'}>
                        {formatLabel(rec.recommendation_status)}
                      </Badge>
                    </div>
                    <p className="text-slate-700 leading-relaxed">{rec.recommendation_reason}</p>
                  </div>
                  <p className="border-t border-slate-200/70 pt-2 text-[11px] text-slate-500">
                    Break reported:{' '}
                    {rec.break_reported_at
                      ? formatDateTimeWithSeconds(rec.break_reported_at)
                      : 'None'}
                  </p>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Safety Incidents */}
      <Card>
        <CardHeader className="pb-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-orange-600" />
              Safety Incidents ({detail.incidents.length})
            </CardTitle>
            <CardDescription>
              Original escalation, acknowledgement, and end-of-session incident states preserved
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          {detail.incidents.length === 0 ? (
            <p className="text-xs text-slate-500">No safety incidents occurred in this session.</p>
          ) : (
            <div className="grid gap-3 md:grid-cols-2 text-xs">
              {detail.incidents.map((inc) => {
                const resolutionLabel = formatIncidentResolutionLabel(
                  inc.resolution_status,
                  inc.resolution_reason,
                  inc.ended_at,
                  sess.session_status,
                )
                const isResolved = resolutionLabel === 'Resolved'
                const isUnresolvedEnd = resolutionLabel === 'Unresolved at Session End'
                return (
                  <div
                    key={inc.incident_identifier}
                    className="flex flex-col justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5"
                  >
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900">
                          {formatLabel(inc.category)}
                        </span>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Badge variant={severityVariant(inc.max_severity)}>
                            {formatLabel(inc.max_severity)}
                          </Badge>
                          <Badge
                            variant={
                              isResolved ? 'low' : isUnresolvedEnd ? 'moderate' : 'neutral'
                            }
                          >
                            {resolutionLabel}
                          </Badge>
                        </div>
                      </div>
                      <p className="text-slate-600">
                        Started {formatDateTimeWithSeconds(inc.started_at)} · Duration{' '}
                        {inc.duration_seconds.toFixed(1)}s · Peak risk{' '}
                        {inc.peak_risk_score != null ? inc.peak_risk_score.toFixed(1) : '—'}
                      </p>
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600">
                        <Badge variant={inc.acknowledged ? 'moderate' : 'neutral'}>
                          {inc.acknowledged ? 'Acknowledged' : 'Unacknowledged'}
                        </Badge>
                        <span>
                          Escalations: <strong>{inc.escalation_count}</strong> · Alerts:{' '}
                          <strong>{inc.notification_count}</strong>
                        </span>
                      </div>
                      {inc.recommendation && (
                        <p className="rounded-lg border border-slate-200/80 bg-white px-2.5 py-1.5 text-slate-700">
                          {inc.recommendation}
                        </p>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Alert Event Lifecycle Timeline */}
      <Card>
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Bell className="h-4 w-4 text-blue-600" />
              Alert Lifecycle Event Log ({filteredAlertEvents.length})
            </CardTitle>
            <CardDescription>
              Granular alert creation, escalation, audio playback, acknowledgement, and resolution
              events
            </CardDescription>
          </div>
          {detail.alert_events.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter alert events by type"
                value={alertEventTypeFilter}
                onChange={(e) => {
                  setAlertEventTypeFilter(e.target.value)
                  setAlertPage(0)
                }}
                className="h-8 rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
              >
                <option value="">All event types</option>
                {Array.from(new Set(detail.alert_events.map((e) => e.event_type))).map((et) => (
                  <option key={et} value={et}>
                    {formatLabel(et)}
                  </option>
                ))}
              </select>
              <select
                aria-label="Filter alert events by severity"
                value={alertEventSeverityFilter}
                onChange={(e) => {
                  setAlertEventSeverityFilter(e.target.value)
                  setAlertPage(0)
                }}
                className="h-8 rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
              >
                <option value="">All severities</option>
                <option value="critical">Critical</option>
                <option value="high">High</option>
                <option value="warning">Warning</option>
                <option value="info">Info</option>
              </select>
            </div>
          )}
        </CardHeader>
        <CardContent>
          {detail.alert_events.length === 0 ? (
            <p className="text-xs text-slate-500">
              No alert lifecycle events recorded for this session.
            </p>
          ) : filteredAlertEvents.length === 0 ? (
            <p className="text-xs text-slate-500">
              No alert events match the selected event/severity filter.
            </p>
          ) : (
            <>
              <Table className="min-w-[820px]">
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead className="min-w-[165px]">Occurred</TableHead>
                    <TableHead className="min-w-[115px]">Event</TableHead>
                    <TableHead className="min-w-[155px]">Category</TableHead>
                    <TableHead className="min-w-[100px]">Severity</TableHead>
                    <TableHead className="min-w-[80px]">Risk</TableHead>
                    <TableHead className="min-w-[240px]">Message</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {pagedAlertEvents.map((evt, idx) => (
                    <TableRow
                      key={`${evt.alert_identifier}-${evt.event_type}-${evt.sequence_number}-${idx}`}
                    >
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {formatDateTimeWithSeconds(evt.occurred_at)}
                      </TableCell>
                      <TableCell className="whitespace-nowrap font-medium text-slate-800">
                        {formatLabel(evt.event_type)}
                      </TableCell>
                      <TableCell className="text-slate-700">{formatLabel(evt.category)}</TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge variant={severityVariant(evt.severity)}>
                          {formatLabel(evt.severity)}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {evt.observed_risk_score != null ? evt.observed_risk_score.toFixed(1) : '—'}
                      </TableCell>
                      <TableCell className="text-slate-600">{evt.message}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>

              {totalAlertPages > 1 && (
                <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-600">
                  <span>
                    Showing {safeAlertPage * ALERT_PAGE_SIZE + 1}–
                    {Math.min((safeAlertPage + 1) * ALERT_PAGE_SIZE, filteredAlertEvents.length)} of{' '}
                    {filteredAlertEvents.length}
                  </span>
                  <div className="flex items-center gap-2">
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={safeAlertPage === 0}
                      onClick={() => setAlertPage((p) => Math.max(0, p - 1))}
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                      Prev
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={safeAlertPage + 1 >= totalAlertPages}
                      onClick={() => setAlertPage((p) => p + 1)}
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>

      <Dialog open={deleteOpen} onOpenChange={setDeleteOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2 text-red-700">
              <AlertTriangle className="h-5 w-5" />
              Confirm Session Deletion
            </DialogTitle>
            <DialogDescription>
              Deleting session <span className="font-mono">{sess.id}</span> removes all associated
              historical analytics, snapshots, incidents, and alert events.
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-3 text-xs text-slate-700">
            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-slate-200 p-3">
              <input
                type="checkbox"
                checked={deleteConfirmed}
                onChange={(e) => setDeleteConfirmed(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-red-600"
              />
              <span>I confirm permanent deletion of this session.</span>
            </label>
          </DialogBody>
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              disabled={!deleteConfirmed || deleteMutation.isPending}
              onClick={() => deleteMutation.mutate()}
            >
              {deleteMutation.isPending && <Loader2 className="h-4 w-4 animate-spin" />}
              Delete Session
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
