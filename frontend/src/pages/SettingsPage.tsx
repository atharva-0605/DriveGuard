import {
  AlertTriangle,
  KeyRound,
  Loader2,
  LogOut,
  ShieldCheck,
} from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { authApi } from '@/api/endpoints'
import { PageHeader } from '@/components/common/PageHeader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  Label,
  PasswordInput,
  PasswordStrengthMeter,
} from '@/components/ui/input'
import { useToast } from '@/components/ui/toast'
import { useAuth } from '@/context/AuthContext'
import { formatDateTimeWithSeconds } from '@/lib/utils'

export function SettingsPage() {
  const { user, logout, clearLocalAuth } = useAuth()
  const { pushToast } = useToast()
  const navigate = useNavigate()

  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [logoutConfirmOpen, setLogoutConfirmOpen] = useState(false)

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault()
    setErrorMsg(null)

    if (!currentPassword || newPassword.length < 12) {
      setErrorMsg('Provide your current password and a new password of at least 12 characters.')
      return
    }
    if (newPassword !== confirmPassword) {
      setErrorMsg('New passwords do not match.')
      return
    }

    setSubmitting(true)
    try {
      const res = await authApi.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      })
      clearLocalAuth()
      pushToast({
        title: 'Password updated',
        description: `${res.message} Please sign in with your new password.`,
        tone: 'success',
      })
      navigate('/login', { replace: true })
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.message : 'Unable to change password.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <PageHeader
        title="Account Settings"
        description="Manage your DriveGuard account credentials and active sign-in session."
      />

      <Card>
        <CardHeader className="pb-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Account Information</CardTitle>
              <CardDescription>Signed-in DriveGuard owner profile</CardDescription>
            </div>
            <Badge variant={user?.is_active ? 'low' : 'neutral'}>
              {user?.is_active ? 'Active Account' : 'Inactive'}
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 lg:col-span-2">
            <p className="text-xs font-medium text-slate-500">Full Name</p>
            <p className="mt-1 break-words font-semibold text-slate-900">
              {user?.full_name ?? '—'}
            </p>
          </div>
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 lg:col-span-4">
            <p className="text-xs font-medium text-slate-500">Email Address</p>
            <p className="mt-1 break-all font-semibold text-slate-900" title={user?.email ?? undefined}>
              {user?.email ?? '—'}
            </p>
          </div>
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 lg:col-span-3">
            <p className="text-xs font-medium text-slate-500">Created</p>
            <p className="mt-1 font-medium text-slate-800">
              {formatDateTimeWithSeconds(user?.created_at)}
            </p>
          </div>
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 lg:col-span-3">
            <p className="text-xs font-medium text-slate-500">Last Login</p>
            <p className="mt-1 font-medium text-slate-800">
              {formatDateTimeWithSeconds(user?.last_login_at)}
            </p>
          </div>
        </CardContent>
      </Card>

      <div className="grid items-start gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-blue-600" />
              Change Password
            </CardTitle>
            <CardDescription>
              Updating your password revokes all active sessions and signs you back out.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handlePasswordChange} className="space-y-4">
              {errorMsg && (
                <div className="rounded-lg border border-red-200 bg-red-50 p-2.5 text-xs text-red-700">
                  {errorMsg}
                </div>
              )}
              <div className="space-y-1.5">
                <Label htmlFor="cur-pw">Current password</Label>
                <PasswordInput
                  id="cur-pw"
                  autoComplete="current-password"
                  placeholder="Enter current password"
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  required
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="new-pw">New password (min 12 chars)</Label>
                <PasswordInput
                  id="new-pw"
                  autoComplete="new-password"
                  placeholder="Enter new password"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  required
                />
                <PasswordStrengthMeter password={newPassword} />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="confirm-pw">Confirm new password</Label>
                <PasswordInput
                  id="confirm-pw"
                  autoComplete="new-password"
                  placeholder="Re-enter new password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                />
              </div>
              <Button type="submit" variant="brand" className="w-full sm:w-auto sm:min-w-44" disabled={submitting}>
                {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
                Update Password
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-indigo-600" />
              Session Control
            </CardTitle>
            <CardDescription>
              End your active DriveGuard session and revoke the current cookie token on this device.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 text-xs leading-relaxed text-slate-600">
              Before signing out, stop any active live monitoring, biometric gate, or camera
              calibration workflow so hardware resources release cleanly.
            </div>
            <Button
              variant="outline"
              className="w-full border-red-200 text-red-600 hover:bg-red-50 hover:text-red-700"
              onClick={() => setLogoutConfirmOpen(true)}
            >
              <LogOut className="h-4 w-4" />
              Sign Out of Current Session
            </Button>
          </CardContent>
        </Card>
      </div>

      <Dialog open={logoutConfirmOpen} onOpenChange={setLogoutConfirmOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <AlertTriangle className="h-5 w-5 text-amber-600" />
              Confirm Sign Out
            </DialogTitle>
            <DialogDescription>
              Signing out revokes your active session token. Any active monitoring or calibration
              workflows should be stopped first.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setLogoutConfirmOpen(false)}>
              Stay Signed In
            </Button>
            <Button
              variant="destructive"
              onClick={async () => {
                setLogoutConfirmOpen(false)
                await logout()
                navigate('/login', { replace: true })
              }}
            >
              <LogOut className="h-4 w-4" />
              Sign Out
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
