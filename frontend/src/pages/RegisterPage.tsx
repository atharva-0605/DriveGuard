import { AlertCircle, ArrowRight, CheckCircle2, Loader2, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'

import { ApiError } from '@/api/client'
import { BrandLogo } from '@/components/common/BrandLogo'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Input,
  Label,
  PasswordInput,
  PasswordStrengthMeter,
} from '@/components/ui/input'
import { useToast } from '@/components/ui/toast'
import { useAuth } from '@/context/AuthContext'

export function RegisterPage() {
  const { isAuthenticated, isLoading: authLoading, register } = useAuth()
  const { pushToast } = useToast()
  const navigate = useNavigate()

  const [fullName, setFullName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  if (!authLoading && isAuthenticated) {
    return <Navigate to="/dashboard" replace />
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setErrorMessage(null)

    const trimmedName = fullName.trim()
    const trimmedEmail = email.trim()

    if (trimmedName.length < 2) {
      setErrorMessage('Full name must be at least 2 characters.')
      return
    }
    if (!trimmedEmail.includes('@')) {
      setErrorMessage('Please enter a valid email address.')
      return
    }
    if (password.length < 12) {
      setErrorMessage('Password must be at least 12 characters long.')
      return
    }
    if (password !== confirmPassword) {
      setErrorMessage('Passwords do not match.')
      return
    }

    setSubmitting(true)
    try {
      await register(trimmedName, trimmedEmail, password)
      pushToast({
        title: 'Account created',
        description: 'Your DriveGuard account is ready.',
        tone: 'success',
      })
      navigate('/dashboard', { replace: true })
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(err.message)
      } else {
        setErrorMessage('Unable to register right now. Please try again.')
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="sd-hero-mesh flex min-h-screen flex-col justify-between px-4 py-4 sm:px-6 lg:px-8">
      <div className="mx-auto flex w-full max-w-5xl items-center justify-between">
        <Link to="/" className="focus-visible:outline-none">
          <BrandLogo />
        </Link>
        <Button variant="ghost" size="sm" asChild>
          <Link to="/">Back to Home</Link>
        </Button>
      </div>

      <div className="mx-auto my-3 grid w-full max-w-5xl items-center gap-8 lg:grid-cols-12 lg:gap-10">
        <div className="hidden w-full min-w-0 space-y-4 lg:col-span-6 lg:block">
          <Badge variant="indigo">Privacy-First Local Workspace</Badge>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Set up your{' '}
            <span className="sd-gradient-text">
              DriveGuard Account
            </span>
          </h1>
          <p className="text-sm leading-relaxed text-slate-600">
            One account lets you manage enrolled driver profiles, record baseline facial
            calibrations, and review session logs and safety analytics stored locally.
          </p>

          <ul className="space-y-2.5 text-xs text-slate-700">
            <li className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-xs">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <span>
                <strong>Explicit biometric consent:</strong> Drivers review and confirm consent
                before any facial embedding samples are collected.
              </span>
            </li>
            <li className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-xs">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
              <span>
                <strong>Personalized baselines:</strong> Separate fatigue and neutral head-pose
                profiles help minimize false alarms.
              </span>
            </li>
            <li className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-xs">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
              <span>
                <strong>Full session ownership:</strong> Export risk timelines as CSV or delete
                sessions and driver templates at any time.
              </span>
            </li>
          </ul>
        </div>

        <div className="mx-auto w-full min-w-0 max-w-md lg:col-span-6">
          <Card className="border-slate-200 shadow-lg shadow-slate-900/5">
            <CardHeader className="space-y-1 p-5 pb-3">
              <CardTitle className="text-lg sm:text-xl">Create your DriveGuard account</CardTitle>
              <CardDescription>
                Manage driver profiles, baseline calibrations, and live safety monitoring.
              </CardDescription>
            </CardHeader>
            <CardContent className="p-5 pt-2">
              <form onSubmit={handleSubmit} className="space-y-3" noValidate>
                {errorMessage && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-2.5 text-xs text-red-700"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{errorMessage}</span>
                  </div>
                )}

                <div className="space-y-1">
                  <Label htmlFor="reg-name">Full name</Label>
                  <Input
                    id="reg-name"
                    type="text"
                    autoComplete="name"
                    placeholder="Enter your full name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    className="h-9"
                    required
                  />
                </div>

                <div className="space-y-1">
                  <Label htmlFor="reg-email">Email address</Label>
                  <Input
                    id="reg-email"
                    type="email"
                    autoComplete="email"
                    placeholder="name@example.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    className="h-9"
                    required
                  />
                </div>

                <div className="space-y-1">
                  <Label htmlFor="reg-password">Password</Label>
                  <PasswordInput
                    id="reg-password"
                    autoComplete="new-password"
                    placeholder="At least 12 characters"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    className="h-9"
                    required
                  />
                  <PasswordStrengthMeter password={password} />
                </div>

                <div className="space-y-1">
                  <Label htmlFor="reg-confirm">Confirm password</Label>
                  <PasswordInput
                    id="reg-confirm"
                    autoComplete="new-password"
                    placeholder="Re-enter your password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    className="h-9"
                    required
                  />
                </div>

                <Button
                  type="submit"
                  variant="brand"
                  className="mt-1 w-full"
                  disabled={submitting}
                >
                  {submitting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Creating account...
                    </>
                  ) : (
                    <>
                      Create account
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </Button>
              </form>

              <div className="mt-4 flex items-center justify-between border-t border-slate-200 pt-3 text-xs text-slate-500">
                <span>Already registered?</span>
                <Link to="/login" className="font-semibold text-blue-600 hover:underline">
                  Sign in
                </Link>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      <p className="text-center text-xs text-slate-500">
        <ShieldCheck className="mr-1 inline h-3.5 w-3.5 text-slate-400" />
        Passwords are hashed locally with Argon2id
      </p>
    </div>
  )
}
