import { AlertCircle, ArrowRight, Eye, Loader2, Lock, ShieldCheck, Smartphone } from 'lucide-react'
import { useState } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { BrandLogo } from '@/components/common/BrandLogo'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input, Label, PasswordInput } from '@/components/ui/input'
import { useToast } from '@/components/ui/toast'
import { useAuth } from '@/context/AuthContext'

export function LoginPage() {
  const { isAuthenticated, isLoading: authLoading, login } = useAuth()
  const { pushToast } = useToast()
  const navigate = useNavigate()
  const location = useLocation()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const redirectTo =
    (location.state as { from?: string } | null)?.from || '/dashboard'

  if (!authLoading && isAuthenticated) {
    return <Navigate to={redirectTo} replace />
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setErrorMessage(null)

    const trimmedEmail = email.trim()
    if (!trimmedEmail || !password) {
      setErrorMessage('Please enter both your email address and password.')
      return
    }

    setSubmitting(true)
    try {
      await login(trimmedEmail, password)
      pushToast({
        title: 'Signed in',
        description: 'Welcome back to DriveGuard.',
        tone: 'success',
      })
      navigate(redirectTo, { replace: true })
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(err.message)
      } else {
        setErrorMessage('Unable to reach the DriveGuard backend server.')
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="sd-hero-mesh flex min-h-screen flex-col justify-between px-4 py-5 sm:px-6 lg:px-8">
      <div className="mx-auto flex w-full max-w-5xl items-center justify-between">
        <Link to="/" className="focus-visible:outline-none">
          <BrandLogo />
        </Link>
        <Button variant="ghost" size="sm" asChild>
          <Link to="/">Back to Home</Link>
        </Button>
      </div>

      <div className="mx-auto my-6 grid w-full max-w-5xl items-center gap-8 lg:grid-cols-12 lg:gap-10">
        <div className="hidden w-full min-w-0 space-y-5 lg:col-span-6 lg:block">
          <Badge variant="primary">In-Cabin Driver Assistance</Badge>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Welcome back to your{' '}
            <span className="sd-gradient-text">
              DriveGuard Workspace
            </span>
          </h1>
          <p className="text-sm leading-relaxed text-slate-600">
            Sign in to verify enrolled drivers, run personalized baseline calibrations, monitor real-time
            fatigue and attention risk, and inspect persisted session history.
          </p>

          <div className="space-y-3 pt-1">
            <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-blue-100 bg-blue-50 text-blue-600">
                <Eye className="h-4 w-4" />
              </div>
              <div>
                <p className="text-xs font-semibold text-slate-900">Calibrated Fatigue &amp; Pose</p>
                <p className="text-xs text-slate-500">
                  Evaluates blink duration, PERCLOS, yawning, and head orientation relative to neutral.
                </p>
              </div>
            </div>
            <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-indigo-100 bg-indigo-50 text-indigo-600">
                <Smartphone className="h-4 w-4" />
              </div>
              <div>
                <p className="text-xs font-semibold text-slate-900">Liveness-Gated Sessions</p>
                <p className="text-xs text-slate-500">
                  Single-use backend biometric verification protects every live monitoring run.
                </p>
              </div>
            </div>
          </div>
        </div>

        <div className="mx-auto w-full min-w-0 max-w-md lg:col-span-6">
          <Card className="border-slate-200 shadow-lg shadow-slate-900/5">
            <CardHeader className="space-y-1.5 pb-4">
              <CardTitle className="text-xl">Sign in to your account</CardTitle>
              <CardDescription>
                Access driver profiles, biometric verification, and live safety telemetry.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleSubmit} className="space-y-4" noValidate>
                {errorMessage && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{errorMessage}</span>
                  </div>
                )}

                <div className="space-y-1.5">
                  <Label htmlFor="login-email">Email address</Label>
                  <Input
                    id="login-email"
                    type="email"
                    autoComplete="email"
                    placeholder="name@example.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    required
                  />
                </div>

                <div className="space-y-1.5">
                  <Label htmlFor="login-password">Password</Label>
                  <PasswordInput
                    id="login-password"
                    autoComplete="current-password"
                    placeholder="Enter your password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                  />
                </div>

                <Button
                  type="submit"
                  variant="brand"
                  className="w-full"
                  disabled={submitting}
                >
                  {submitting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Signing in...
                    </>
                  ) : (
                    <>
                      Sign in
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </Button>
              </form>

              <div className="mt-5 flex items-center justify-between border-t border-slate-200 pt-4 text-xs text-slate-500">
                <span>New to DriveGuard?</span>
                <Link to="/register" className="font-semibold text-blue-600 hover:underline">
                  Create an account
                </Link>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      <div className="mx-auto flex flex-wrap items-center justify-center gap-4 text-center text-xs text-slate-500">
        <span className="inline-flex items-center gap-1.5">
          <Lock className="h-3.5 w-3.5 text-slate-400" />
          Protected local session authentication
        </span>
        <span className="inline-flex items-center gap-1.5">
          <ShieldCheck className="h-3.5 w-3.5 text-slate-400" />
          Passwords verified locally via Argon2id
        </span>
      </div>
    </div>
  )
}
