import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { analyticsApi, driversApi } from '@/api/endpoints'
import { AnalyticsFilterBar } from '@/components/analytics/AnalyticsFilterBar'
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
import { formatDateTimeWithSeconds, formatDurationSec, formatLabel } from '@/lib/utils'
import type { SessionSummaryResponse } from '@/types/api'

const PAGE_SIZE = 15

function sessionStatusVariant(status: string) {
  const s = status.toUpperCase()
  if (s === 'COMPLETED') return 'low' as const
  if (s === 'ACTIVE') return 'primary' as const
  if (s === 'INTERRUPTED') return 'moderate' as const
  return 'critical' as const
}

function riskScoreVariant(score: number | null) {
  if (score == null) return 'neutral' as const
  if (score < 25) return 'low' as const
  if (score < 50) return 'moderate' as const
  if (score < 75) return 'high' as const
  return 'critical' as const
}

export function SessionHistoryPage() {
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [driverId, setDriverId] = useState('')
  const [dateRange, setDateRange] = useState<DateRangeState>(DEFAULT_DATE_RANGE)
  const [sessionStatus, setSessionStatus] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [sortBy, setSortBy] = useState('started_at')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)

  const [deleteTarget, setDeleteTarget] = useState<SessionSummaryResponse | null>(null)
  const [deleteConfirmed, setDeleteConfirmed] = useState(false)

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

  const sessionsQuery = useQuery({
    queryKey: [
      'analytics',
      'sessions',
      'list',
      driverId,
      utcBounds.start_from,
      utcBounds.start_to,
      sessionStatus,
      debouncedSearch,
      sortBy,
      sortDir,
      page,
    ],
    queryFn: () =>
      analyticsApi.sessions({
        driver_id: driverId || undefined,
        start_from: utcBounds.start_from,
        start_to: utcBounds.start_to,
        session_status: sessionStatus || undefined,
        search: debouncedSearch || undefined,
        sort_by: sortBy,
        sort_dir: sortDir,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  })

  const deleteMutation = useMutation({
    mutationFn: (sessionId: string) => analyticsApi.deleteSession(sessionId),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ['analytics'] })
      setDeleteTarget(null)
      setDeleteConfirmed(false)
      pushToast({
        title: 'Session deleted',
        description: `Deleted session ${res.session_id} and cascaded history.`,
        tone: 'success',
      })
    },
    onError: (err) => {
      pushToast({
        title: 'Unable to delete session',
        description: err instanceof ApiError ? err.message : 'Deletion failed.',
        tone: 'error',
      })
    },
  })

  const drivers = useMemo(() => driversQuery.data ?? [], [driversQuery.data])
  const driverByPk = useMemo(() => {
    const map = new Map<number, { id: string; name: string }>()
    for (const d of drivers) {
      map.set(d.id, { id: d.driver_identifier, name: d.display_name })
    }
    return map
  }, [drivers])

  const items = sessionsQuery.data?.items ?? []
  const totalMatching = sessionsQuery.data?.total ?? items.length
  const totalPages = Math.max(1, Math.ceil(totalMatching / PAGE_SIZE))

  const handleExportCurrentPage = () => {
    if (items.length === 0) return
    downloadCsvFile(
      `driveguard-sessions-page-${page + 1}.csv`,
      items,
      [
        { header: 'session_id', value: (s) => s.id },
        {
          header: 'driver',
          value: (s) => {
            const drv = driverByPk.get(s.driver_pk)
            return drv ? `${drv.name} (${drv.id})` : `driver_pk_${s.driver_pk}`
          },
        },
        { header: 'started_at_utc', value: (s) => s.started_at },
        { header: 'ended_at_utc', value: (s) => s.ended_at ?? 'NOT_RECORDED' },
        { header: 'duration_seconds', value: (s) => s.duration_seconds },
        { header: 'session_status', value: (s) => s.session_status },
        { header: 'termination_reason', value: (s) => s.termination_reason },
        { header: 'average_valid_risk_score', value: (s) => s.average_risk_score ?? 'UNAVAILABLE' },
        { header: 'maximum_valid_risk_score', value: (s) => s.maximum_risk_score ?? 'UNAVAILABLE' },
        { header: 'valid_risk_observations', value: (s) => s.valid_risk_observation_count },
        { header: 'partial_risk_observations', value: (s) => s.partial_risk_observation_count },
        { header: 'unique_incidents', value: (s) => s.total_incidents },
        { header: 'recorded_alerts', value: (s) => s.total_alerts },
        { header: 'rest_recommendations', value: (s) => s.rest_recommendation_count },
      ],
    )
    pushToast({
      title: 'CSV exported',
      description: `Exported ${items.length} sessions from page ${page + 1} (of ${totalMatching} matching).`,
      tone: 'info',
    })
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Session History"
        description="Browse, filter, inspect, and manage persisted driving sessions stored in SQLite."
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
          setSessionStatus('')
          setSearchInput('')
          setDebouncedSearch('')
          setSortBy('started_at')
          setSortDir('desc')
          setPage(0)
        }}
        onRefresh={() => void sessionsQuery.refetch()}
        isFetching={sessionsQuery.isFetching}
        extraControls={
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1 sm:col-span-2">
              <Label htmlFor="session-search">Search session ID or driver</Label>
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <Input
                  id="session-search"
                  placeholder="Search full history by session ID or driver..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  className="h-9 pl-10"
                />
              </div>
            </div>

            <div className="space-y-1">
              <Label htmlFor="session-status-filter">Session Status</Label>
              <select
                id="session-status-filter"
                value={sessionStatus}
                onChange={(e) => {
                  setSessionStatus(e.target.value)
                  setPage(0)
                }}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800"
              >
                <option value="">All statuses</option>
                <option value="COMPLETED">Completed</option>
                <option value="INTERRUPTED">Interrupted</option>
                <option value="FAILED">Failed</option>
                <option value="ACTIVE">Active</option>
              </select>
            </div>

            <div className="space-y-1">
              <Label htmlFor="session-sort">Sort Order</Label>
              <select
                id="session-sort"
                value={`${sortBy}:${sortDir}`}
                onChange={(e) => {
                  const [col, dir] = e.target.value.split(':')
                  setSortBy(col)
                  setSortDir(dir === 'asc' ? 'asc' : 'desc')
                  setPage(0)
                }}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800"
              >
                <option value="started_at:desc">Newest first</option>
                <option value="started_at:asc">Oldest first</option>
                <option value="duration_seconds:desc">Longest duration</option>
                <option value="average_risk_score:desc">Highest avg risk</option>
                <option value="maximum_risk_score:desc">Highest peak risk</option>
                <option value="total_incidents:desc">Most incidents</option>
              </select>
            </div>
          </div>
        }
      />

      <Card>
        <CardHeader className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle>Persisted Sessions</CardTitle>
            <CardDescription>
              Showing {items.length} on this page · {totalMatching} total matching records across full history
            </CardDescription>
          </div>
          <Badge variant="neutral">
            Page {page + 1} of {totalPages}
          </Badge>
        </CardHeader>
        <CardContent>
          {sessionsQuery.isLoading ? (
            <div className="space-y-2.5">
              <Skeleton className="h-12 w-full" />
              <Skeleton className="h-12 w-full" />
              <Skeleton className="h-12 w-full" />
            </div>
          ) : sessionsQuery.isError ? (
            <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-center text-xs text-red-700">
              Failed to load sessions. Please verify backend connectivity.
            </div>
          ) : items.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-8 text-center">
              <p className="text-sm font-medium text-slate-800">No sessions match these filters</p>
              <p className="mt-1 text-xs text-slate-500">
                Try clearing date/status filters or complete an authenticated live monitoring session.
              </p>
            </div>
          ) : (
            <Table className="min-w-[1100px]">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="min-w-[145px]">Session ID</TableHead>
                  <TableHead className="min-w-[145px]">Driver</TableHead>
                  <TableHead className="min-w-[170px]">Started</TableHead>
                  <TableHead className="min-w-[170px]">Ended</TableHead>
                  <TableHead className="min-w-[100px]">Duration</TableHead>
                  <TableHead className="min-w-[115px]">Status</TableHead>
                  <TableHead className="min-w-[165px]">Avg / Peak Risk</TableHead>
                  <TableHead className="min-w-[95px]">Incidents</TableHead>
                  <TableHead className="min-w-[100px]">Alerts</TableHead>
                  <TableHead className="min-w-[130px] text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {items.map((sess) => {
                  const drv = driverByPk.get(sess.driver_pk)
                  return (
                    <TableRow key={sess.id}>
                      <TableCell className="whitespace-nowrap font-mono text-[11px] font-medium text-slate-800">
                        <div className="flex items-center gap-1.5">
                          <Link
                            to={`/sessions/${encodeURIComponent(sess.id)}`}
                            title={sess.id}
                            className="text-blue-600 hover:underline"
                          >
                            {sess.id.slice(0, 14)}…
                          </Link>
                          <button
                            type="button"
                            onClick={() => {
                              void navigator.clipboard?.writeText(sess.id)
                              pushToast({
                                title: 'Session ID copied',
                                description: sess.id,
                                tone: 'info',
                              })
                            }}
                            className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                            aria-label={`Copy full session ID ${sess.id}`}
                            title={`Copy full ID: ${sess.id}`}
                          >
                            <Copy className="h-3 w-3 shrink-0" />
                          </button>
                        </div>
                      </TableCell>
                      <TableCell className="text-slate-700">
                        {drv ? `${drv.name} (${drv.id})` : `Driver #${sess.driver_pk}`}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {formatDateTimeWithSeconds(sess.started_at)}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-600 tabular-nums">
                        {sess.ended_at ? formatDateTimeWithSeconds(sess.ended_at) : 'Not recorded'}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-slate-700 tabular-nums">
                        {formatDurationSec(sess.duration_seconds)}
                      </TableCell>
                      <TableCell className="whitespace-nowrap">
                        <Badge variant={sessionStatusVariant(sess.session_status)}>
                          {formatLabel(sess.session_status)}
                        </Badge>
                      </TableCell>
                      <TableCell className="whitespace-nowrap">
                        <div className="flex items-center gap-1.5">
                          <Badge variant={riskScoreVariant(sess.average_risk_score)}>
                            {sess.average_risk_score != null
                              ? `Avg ${sess.average_risk_score.toFixed(1)}`
                              : 'Unavailable'}
                          </Badge>
                          {sess.maximum_risk_score != null && (
                            <Badge variant={riskScoreVariant(sess.maximum_risk_score)}>
                              Peak {sess.maximum_risk_score.toFixed(1)}
                            </Badge>
                          )}
                        </div>
                      </TableCell>
                      <TableCell className="whitespace-nowrap font-medium text-slate-800 tabular-nums">
                        {sess.total_incidents}
                      </TableCell>
                      <TableCell
                        className="whitespace-nowrap text-slate-600 tabular-nums"
                        title="Unique/triggered alerts recorded on session"
                      >
                        {sess.total_alerts} alerts
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <Button variant="ghost" size="sm" asChild>
                            <Link to={`/sessions/${encodeURIComponent(sess.id)}`}>
                              <ExternalLink className="h-3.5 w-3.5 shrink-0" />
                              Details
                            </Link>
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            disabled={sess.session_status.toUpperCase() === 'ACTIVE'}
                            onClick={() => {
                              setDeleteTarget(sess)
                              setDeleteConfirmed(false)
                            }}
                            aria-label={`Delete session ${sess.id}`}
                            title={
                              sess.session_status.toUpperCase() === 'ACTIVE'
                                ? 'Stop active session before deleting'
                                : 'Delete session'
                            }
                          >
                            <Trash2 className="h-3.5 w-3.5 text-slate-500 hover:text-red-600" />
                          </Button>
                        </div>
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

      {/* Delete Confirmation Dialog */}
      <Dialog
        open={Boolean(deleteTarget)}
        onOpenChange={(open) => {
          if (!open) setDeleteTarget(null)
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2 text-red-700">
              <AlertTriangle className="h-5 w-5" />
              Delete Monitoring Session
            </DialogTitle>
            <DialogDescription>
              This permanently removes session <span className="font-mono">{deleteTarget?.id}</span>{' '}
              along with its risk snapshots, safety incidents, alert events, and rest records.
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
              <span>Confirm permanent deletion of this monitoring session and its persisted timeline.</span>
            </label>
          </DialogBody>
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              disabled={!deleteConfirmed || deleteMutation.isPending}
              onClick={() => deleteTarget && deleteMutation.mutate(deleteTarget.id)}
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
