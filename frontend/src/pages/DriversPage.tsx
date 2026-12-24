import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowRight,
  Camera,
  CheckCircle2,
  Loader2,
  Plus,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  UserCheck,
  UserPlus,
  Video,
  XCircle,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { driversApi } from '@/api/endpoints'
import { PageHeader } from '@/components/common/PageHeader'
import { CameraPreviewCanvas } from '@/components/monitoring/CameraPreviewCanvas'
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
import { Switch } from '@/components/ui/switch'
import { useToast } from '@/components/ui/toast'
import { useMonitoringStreams } from '@/hooks/useMonitoringStreams'
import { formatDateTime, formatLabel } from '@/lib/utils'
import type { DriverProfileResponse } from '@/types/api'

function statusBadgeVariant(status: string) {
  const s = status.toLowerCase()
  if (s === 'enrolled' || s === 'calibrated' || s === 'completed') return 'low' as const
  if (s === 'pending' || s === 'not_enrolled' || s === 'uncalibrated') return 'neutral' as const
  return 'moderate' as const
}

function driverInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean)
  if (parts.length === 0) return 'DR'
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase()
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase()
}

export function DriversPage() {
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const driversQuery = useQuery({
    queryKey: ['drivers'],
    queryFn: () => driversApi.list(),
  })

  // Create driver dialog state
  const [createOpen, setCreateOpen] = useState(false)
  const [newDriverId, setNewDriverId] = useState('')
  const [newDisplayName, setNewDisplayName] = useState('')
  const [createError, setCreateError] = useState<string | null>(null)

  // Enrollment modal state
  const [enrollDriver, setEnrollDriver] = useState<DriverProfileResponse | null>(null)
  const [consentConfirmed, setConsentConfirmed] = useState(false)
  const [overwriteTemplate, setOverwriteTemplate] = useState(false)
  const [isEnrolling, setIsEnrolling] = useState(false)
  const [enrollStatusMsg, setEnrollStatusMsg] = useState<string | null>(null)
  const [enrollSamples, setEnrollSamples] = useState({ captured: 0, target: 7, completed: false })

  // Delete confirmation modal state
  const [deleteDriver, setDeleteDriver] = useState<DriverProfileResponse | null>(null)
  const [deleteConfirmed, setDeleteConfirmed] = useState(false)
  const [deleteLocalFiles, setDeleteLocalFiles] = useState(false)

  const streams = useMonitoringStreams(Boolean(enrollDriver && isEnrolling), {
    onEnrollment: (evt) => {
      if (!enrollDriver) return
      if (evt.driver_id && evt.driver_id !== enrollDriver.driver_identifier) return
      setEnrollSamples({
        captured: evt.captured_samples,
        target: evt.target_samples,
        completed: evt.completed,
      })
      setEnrollStatusMsg(evt.message)
      if (evt.completed) {
        setIsEnrolling(false)
        queryClient.invalidateQueries({ queryKey: ['drivers'] })
        pushToast({
          title: 'Biometric enrollment complete',
          description: `${enrollDriver.display_name} enrolled successfully.`,
          tone: 'success',
        })
      }
    },
  })

  const createMutation = useMutation({
    mutationFn: driversApi.create,
    onSuccess: (created) => {
      queryClient.invalidateQueries({ queryKey: ['drivers'] })
      setCreateOpen(false)
      setNewDriverId('')
      setNewDisplayName('')
      setCreateError(null)
      pushToast({
        title: 'Driver profile created',
        description: `${created.display_name} (${created.driver_identifier}) is ready for biometric enrollment.`,
        tone: 'success',
      })
    },
    onError: (err) => {
      setCreateError(err instanceof ApiError ? err.message : 'Failed to create driver.')
    },
  })

  const deleteMutation = useMutation({
    mutationFn: ({
      driverId,
      confirm,
      deleteFiles,
    }: {
      driverId: string
      confirm: boolean
      deleteFiles: boolean
    }) => driversApi.remove(driverId, { confirm, delete_local_files: deleteFiles }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ['drivers'] })
      setDeleteDriver(null)
      setDeleteConfirmed(false)
      setDeleteLocalFiles(false)
      pushToast({
        title: 'Driver profile deleted',
        description: res.partial_failures.length
          ? `Removed database record; partial file warnings: ${res.partial_failures.join(', ')}`
          : `Deleted ${res.driver_identifier}.`,
        tone: res.partial_failures.length ? 'warning' : 'success',
      })
    },
    onError: (err) => {
      pushToast({
        title: 'Deletion failed',
        description: err instanceof ApiError ? err.message : 'Unable to delete driver.',
        tone: 'error',
      })
    },
  })

  // Poll REST enrollment status as reliable completion fallback while active
  useEffect(() => {
    if (!enrollDriver || !isEnrolling) return
    const timer = window.setInterval(async () => {
      try {
        const status = await driversApi.getEnrollmentStatus(enrollDriver.driver_identifier)
        setEnrollSamples({
          captured: status.captured_samples,
          target: status.target_samples,
          completed: status.completed,
        })
        setEnrollStatusMsg(status.message)
        if (status.completed || !status.active) {
          setIsEnrolling(false)
          if (status.completed) {
            queryClient.invalidateQueries({ queryKey: ['drivers'] })
            pushToast({
              title: 'Biometric enrollment complete',
              description: `${enrollDriver.display_name} enrolled successfully.`,
              tone: 'success',
            })
          }
        }
      } catch {
        // Transient network poll error ignored while WS active
      }
    }, 1000)

    return () => window.clearInterval(timer)
  }, [enrollDriver, isEnrolling, queryClient, pushToast])

  const openEnrollModal = (driver: DriverProfileResponse) => {
    streams.clearWorkflowEvents()
    setEnrollDriver(driver)
    setConsentConfirmed(false)
    setOverwriteTemplate(driver.local_biometric_present)
    setIsEnrolling(false)
    setEnrollSamples({ captured: 0, target: 7, completed: false })
    setEnrollStatusMsg(null)
  }

  const handleStartEnrollment = async () => {
    if (!enrollDriver || !consentConfirmed) return
    streams.clearWorkflowEvents()
    setEnrollStatusMsg('Starting backend camera capture...')
    try {
      const res = await driversApi.startEnrollment(enrollDriver.driver_identifier, {
        consent_confirmed: true,
        overwrite: overwriteTemplate,
      })
      setIsEnrolling(res.started)
      setEnrollStatusMsg(res.message)
    } catch (err) {
      setIsEnrolling(false)
      setEnrollStatusMsg(
        err instanceof ApiError ? err.message : 'Unable to start biometric enrollment.',
      )
    }
  }

  const handleCancelEnrollment = () => {
    const targetDriverId = enrollDriver?.driver_identifier
    const wasEnrolling = isEnrolling
    setIsEnrolling(false)
    setEnrollDriver(null)
    if (wasEnrolling && targetDriverId) {
      void driversApi.cancelEnrollment(targetDriverId).catch(() => {})
    }
  }

  const drivers = driversQuery.data ?? []

  return (
    <div className="space-y-6">
      <PageHeader
        title="Driver Profiles"
        description="Register drivers under your account, record explicit biometric consent, and manage local facial templates."
        actions={
          <Button
          variant="brand"
          onClick={() => {
            setCreateError(null)
            setCreateOpen(true)
          }}
        >
            <Plus className="h-4 w-4" />
            Add Driver Profile
          </Button>
        }
      />

      <Card className="border-blue-200 bg-blue-50/70 shadow-xs">
        <CardContent className="flex items-start gap-3 p-4 text-xs text-slate-700 sm:items-center">
          <div className="flex h-8 w-8 min-h-8 min-w-8 shrink-0 items-center justify-center rounded-lg border border-blue-200 bg-white text-blue-600">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <p className="leading-relaxed">
            Facial embeddings are stored locally on the backend in AES-256-GCM encrypted profile
            files (key stored outside the repository and database) and are never exposed in API
            responses or browser storage. Explicit driver consent and live webcam samples are
            required for enrollment.
          </p>
        </CardContent>
      </Card>

      {driversQuery.isLoading ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          <Skeleton className="h-56 w-full" />
          <Skeleton className="h-56 w-full" />
        </div>
      ) : drivers.length === 0 ? (
        <Card className="border-slate-200">
          <CardContent className="flex flex-col items-center justify-center px-6 py-12 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-blue-100 bg-blue-50 text-blue-600 shadow-xs">
              <UserPlus className="h-6 w-6" />
            </div>
            <h3 className="mt-4 text-base font-semibold text-slate-900">
              No drivers registered yet
            </h3>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-500">
              Create your first driver profile, review and confirm biometric consent, and capture 5–10
              natural facial samples across slight head movements.
            </p>
            <Button variant="brand" className="mt-5" onClick={() => setCreateOpen(true)}>
              <Plus className="h-4 w-4" />
              Create Driver Profile
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
          {drivers.map((driver) => {
            const hasConsent = Boolean(driver.biometric_consent_at)
            return (
              <Card
                key={driver.id}
                className="flex flex-col justify-between border-slate-200 transition-all duration-150 hover:border-blue-200 hover:shadow-md"
              >
                <CardHeader className="pb-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <div className="sd-brand-gradient flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-xs font-bold text-white shadow-xs">
                        {driverInitials(driver.display_name)}
                      </div>
                      <div className="min-w-0">
                        <CardTitle className="truncate text-base">{driver.display_name}</CardTitle>
                        <CardDescription className="truncate font-mono text-xs">
                          {driver.driver_identifier}
                        </CardDescription>
                      </div>
                    </div>
                    <Badge variant={statusBadgeVariant(driver.biometric_enrollment_status)}>
                      {formatLabel(driver.biometric_enrollment_status)}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="grid grid-cols-2 gap-2.5 rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs">
                    <div>
                      <p className="text-[11px] text-slate-500">Local Biometric</p>
                      <p className="mt-0.5 font-semibold text-slate-800">
                        {driver.local_biometric_present ? 'Template Enrolled' : 'Not Enrolled'}
                      </p>
                    </div>
                    <div className="min-w-0">
                      <p className="text-[11px] text-slate-500">Biometric Consent</p>
                      {hasConsent ? (
                        <div className="mt-0.5 space-y-0.5">
                          <p className="flex items-center gap-1 font-semibold text-emerald-700">
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                            <span>Recorded</span>
                          </p>
                          <p className="text-[11px] text-slate-600">
                            {formatDateTime(driver.biometric_consent_at)}
                          </p>
                        </div>
                      ) : (
                        <p className="mt-0.5 font-medium text-amber-700">Consent Pending</p>
                      )}
                    </div>
                    <div>
                      <p className="text-[11px] text-slate-500">Fatigue Baseline</p>
                      <Badge
                        variant={driver.local_fatigue_calibrated ? 'low' : 'neutral'}
                        className="mt-1"
                      >
                        {driver.local_fatigue_calibrated ? 'Calibrated' : 'Uncalibrated'}
                      </Badge>
                    </div>
                    <div>
                      <p className="text-[11px] text-slate-500">Attention Baseline</p>
                      <Badge
                        variant={driver.local_attention_calibrated ? 'low' : 'neutral'}
                        className="mt-1"
                      >
                        {driver.local_attention_calibrated ? 'Calibrated' : 'Uncalibrated'}
                      </Badge>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      variant={driver.local_biometric_present ? 'outline' : 'brand'}
                      size="sm"
                      className="flex-1"
                      onClick={() => openEnrollModal(driver)}
                    >
                      <Camera className="h-3.5 w-3.5" />
                      {driver.local_biometric_present ? 'Re-enroll Face' : 'Enroll Face'}
                    </Button>
                    <Button variant="outline" size="sm" asChild>
                      <Link to="/calibration">
                        <SlidersHorizontal className="h-3.5 w-3.5" />
                        Calibrate
                      </Link>
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon"
                      className="text-slate-500 hover:bg-red-50 hover:text-red-600"
                      onClick={() => {
                        setDeleteDriver(driver)
                        setDeleteConfirmed(false)
                        setDeleteLocalFiles(false)
                      }}
                      aria-label={`Delete ${driver.display_name}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

      {/* Create Driver Dialog */}
      <Dialog
        open={createOpen}
        onOpenChange={(open) => {
          setCreateOpen(open)
          if (!open) setCreateError(null)
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Add Driver Profile</DialogTitle>
            <DialogDescription>
              Create a unique driver profile for biometric enrollment and personalized calibration.
            </DialogDescription>
          </DialogHeader>
          <form
            className="flex min-h-0 flex-1 flex-col"
            onSubmit={(e) => {
              e.preventDefault()
              setCreateError(null)
              const cleanId = newDriverId.trim()
              const cleanName = newDisplayName.trim()
              if (!cleanId) {
                setCreateError('Driver identifier is required.')
                return
              }
              if (!/^[A-Za-z0-9_-]{1,64}$/.test(cleanId)) {
                setCreateError(
                  'Driver identifier must be 1–64 characters using only letters, numbers, underscores (_), and hyphens (-).',
                )
                return
              }
              if (!cleanName) {
                setCreateError('Display name is required and cannot be blank.')
                return
              }
              createMutation.mutate({
                driver_identifier: cleanId,
                display_name: cleanName,
              })
            }}
          >
            <DialogBody className="space-y-4">
              {createError && (
                <div className="rounded-lg border border-red-200 bg-red-50 p-2.5 text-xs text-red-700">
                  {createError}
                </div>
              )}
              <div className="space-y-1.5">
                <Label htmlFor="driver-id">Driver Identifier</Label>
                <Input
                  id="driver-id"
                  placeholder="e.g. 1"
                  value={newDriverId}
                  onChange={(e) => setNewDriverId(e.target.value)}
                  required
                />
                <p className="text-[11px] text-slate-500">
                  Enter a unique driver identifier, such as 1, 2, or 3.
                </p>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="driver-name">Display Name</Label>
                <Input
                  id="driver-name"
                  placeholder="Enter driver display name"
                  value={newDisplayName}
                  onChange={(e) => setNewDisplayName(e.target.value)}
                  required
                />
              </div>
            </DialogBody>
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setCreateOpen(false)}>
                Cancel
              </Button>
              <Button type="submit" variant="brand" disabled={createMutation.isPending}>
                {createMutation.isPending && <Loader2 className="h-4 w-4 animate-spin" />}
                Create Driver
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      {/* Biometric Enrollment Dialog — Sticky Header/Footer + Independently Scrollable Body */}
      <Dialog
        open={Boolean(enrollDriver)}
        onOpenChange={(open) => {
          if (!open) handleCancelEnrollment()
        }}
      >
        <DialogContent className="max-w-xl">
          <DialogHeader className="py-3.5">
            <DialogTitle className="flex items-center gap-2">
              <UserCheck className="h-5 w-5 text-blue-600" />
              Guided Biometric Enrollment — {enrollDriver?.display_name}
            </DialogTitle>
            <DialogDescription>
              Captures normalized facial embeddings while checking sharpness and single-face presence.
            </DialogDescription>
          </DialogHeader>

          <DialogBody className="space-y-3 py-3">
            <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-2.5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Step 1 · Explicit Consent
              </p>
              <label className="flex cursor-pointer items-start gap-2.5 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={consentConfirmed}
                  disabled={isEnrolling || enrollSamples.completed}
                  onChange={(e) => setConsentConfirmed(e.target.checked)}
                  className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                />
                <span>
                  I explicitly consent to capture and store local facial recognition embeddings for{' '}
                  <strong>{enrollDriver?.driver_identifier}</strong> (encrypted at rest on the
                  backend with AES-256-GCM in access-restricted local files). No raw webcam photos
                  or video recordings are saved.
                </span>
              </label>

              {enrollDriver?.local_biometric_present && (
                <div className="flex items-center justify-between border-t border-slate-200 pt-2">
                  <span className="text-xs text-slate-600">
                    Overwrite existing facial template on re-enrollment
                  </span>
                  <Switch
                    checked={overwriteTemplate}
                    disabled={isEnrolling || enrollSamples.completed}
                    onCheckedChange={setOverwriteTemplate}
                  />
                </div>
              )}
            </div>

            <div className="flex justify-center">
              <CameraPreviewCanvas
                bindPreviewImage={streams.bindPreviewImage}
                hasPreviewFrame={streams.hasPreviewFrame}
                previewState={streams.previewState}
                previewFps={streams.clientPreviewFps}
                cameraError={streams.cameraError}
                workflowActive={isEnrolling}
                aspectClassName="aspect-[4/3] h-[186px] w-auto max-w-full sm:h-[200px]"
                idleTitle="Enrollment Camera Idle"
                idleDescription="Confirm consent above and click Start Guided Enrollment below to activate the camera."
              />
            </div>

            {enrollSamples.completed ? (
              <div className="space-y-2.5 rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-emerald-900">
                <div className="flex items-start gap-2.5">
                  <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
                  <div>
                    <p className="text-sm font-semibold">Enrollment Complete</p>
                    <p className="mt-0.5 text-emerald-800">
                      Captured {enrollSamples.captured} valid facial samples and recorded explicit
                      consent for <strong>{enrollDriver?.display_name}</strong>.
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <Button variant="brand" size="sm" asChild onClick={() => setEnrollDriver(null)}>
                    <Link to="/calibration">
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      Go to Calibration
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                  </Button>
                  <Button variant="outline" size="sm" asChild onClick={() => setEnrollDriver(null)}>
                    <Link to="/monitoring">
                      <Video className="h-3.5 w-3.5" />
                      Start Live Monitoring
                    </Link>
                  </Button>
                </div>
              </div>
            ) : (
              <div className="space-y-2 rounded-xl border border-slate-200 bg-white p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700">
                    Step 2 · Facial samples: {enrollSamples.captured} of {enrollSamples.target}
                  </span>
                  {isEnrolling ? (
                    <Badge variant="primary">Capturing — turn head slightly</Badge>
                  ) : (
                    <Badge variant="neutral">Waiting to start</Badge>
                  )}
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-blue-600 transition-all duration-300"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.round((enrollSamples.captured / Math.max(1, enrollSamples.target)) * 100),
                      )}%`,
                    }}
                  />
                </div>
                {enrollStatusMsg && <p className="text-xs text-slate-600">{enrollStatusMsg}</p>}
              </div>
            )}
          </DialogBody>

          <DialogFooter className="py-3">
            <Button type="button" variant="outline" onClick={handleCancelEnrollment}>
              <XCircle className="h-4 w-4" />
              {isEnrolling ? 'Cancel Enrollment' : 'Close'}
            </Button>
            {!isEnrolling && !enrollSamples.completed && (
              <Button
                type="button"
                variant="brand"
                disabled={!consentConfirmed}
                onClick={() => void handleStartEnrollment()}
              >
                <Camera className="h-4 w-4" />
                Start Guided Enrollment
              </Button>
            )}
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Delete Confirmation Dialog */}
      <Dialog open={Boolean(deleteDriver)} onOpenChange={(open) => !open && setDeleteDriver(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2 text-red-700">
              <AlertTriangle className="h-5 w-5" />
              Delete Driver Profile
            </DialogTitle>
            <DialogDescription>
              This permanently deletes <strong>{deleteDriver?.display_name}</strong> (
              <span className="font-mono">{deleteDriver?.driver_identifier}</span>) from the
              database.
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
              <span>
                I understand this deletion is permanent and confirm removing this driver profile.
              </span>
            </label>

            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-slate-200 p-3">
              <input
                type="checkbox"
                checked={deleteLocalFiles}
                onChange={(e) => setDeleteLocalFiles(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-600"
              />
              <span>Also remove local biometric template and fatigue/attention calibration files.</span>
            </label>
          </DialogBody>

          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteDriver(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              disabled={!deleteConfirmed || deleteMutation.isPending}
              onClick={() => {
                if (!deleteDriver) return
                deleteMutation.mutate({
                  driverId: deleteDriver.driver_identifier,
                  confirm: true,
                  deleteFiles: deleteLocalFiles,
                })
              }}
            >
              {deleteMutation.isPending && <Loader2 className="h-4 w-4 animate-spin" />}
              Delete Driver
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
