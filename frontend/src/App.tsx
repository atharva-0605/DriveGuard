import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MotionConfig } from 'framer-motion'
import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

import { ProtectedRoute } from '@/components/common/ProtectedRoute'
import { Skeleton } from '@/components/ui/input'
import { ToastProvider } from '@/components/ui/toast'
import { AuthProvider } from '@/context/AuthContext'
import { AppShell } from '@/layouts/AppShell'
import { LandingPage } from '@/pages/LandingPage'

const LoginPage = lazy(() =>
  import('@/pages/LoginPage').then((m) => ({ default: m.LoginPage })),
)
const RegisterPage = lazy(() =>
  import('@/pages/RegisterPage').then((m) => ({ default: m.RegisterPage })),
)
const OverviewPage = lazy(() =>
  import('@/pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
)
const LiveMonitoringPage = lazy(() =>
  import('@/pages/LiveMonitoringPage').then((m) => ({ default: m.LiveMonitoringPage })),
)
const DriversPage = lazy(() =>
  import('@/pages/DriversPage').then((m) => ({ default: m.DriversPage })),
)
const CalibrationPage = lazy(() =>
  import('@/pages/CalibrationPage').then((m) => ({ default: m.CalibrationPage })),
)
const SafetyAnalyticsPage = lazy(() =>
  import('@/pages/SafetyAnalyticsPage').then((m) => ({ default: m.SafetyAnalyticsPage })),
)
const SessionHistoryPage = lazy(() =>
  import('@/pages/SessionHistoryPage').then((m) => ({ default: m.SessionHistoryPage })),
)
const SessionDetailPage = lazy(() =>
  import('@/pages/SessionDetailPage').then((m) => ({ default: m.SessionDetailPage })),
)
const IncidentHistoryPage = lazy(() =>
  import('@/pages/IncidentHistoryPage').then((m) => ({ default: m.IncidentHistoryPage })),
)
const SettingsPage = lazy(() =>
  import('@/pages/SettingsPage').then((m) => ({ default: m.SettingsPage })),
)
const SnakeGamePage = lazy(() =>
  import('@/pages/SnakeGamePage').then((m) => ({ default: m.SnakeGamePage })),
)

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 5_000,
      refetchOnWindowFocus: false,
    },
  },
})

function PageLoadingFallback() {
  return (
    <div className="space-y-4 p-4">
      <Skeleton className="h-10 w-64" />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-32 w-full" />
      </div>
      <Skeleton className="h-64 w-full" />
    </div>
  )
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={queryClient}>
        <ToastProvider>
          <AuthProvider>
            <BrowserRouter>
              <Suspense fallback={<PageLoadingFallback />}>
                <Routes>
                  <Route path="/" element={<LandingPage />} />
                  <Route path="/login" element={<LoginPage />} />
                  <Route path="/register" element={<RegisterPage />} />

                  <Route element={<ProtectedRoute />}>
                    <Route element={<AppShell />}>
                      <Route path="/dashboard" element={<OverviewPage />} />
                      <Route path="/monitoring" element={<LiveMonitoringPage />} />
                      <Route path="/drivers" element={<DriversPage />} />
                      <Route path="/calibration" element={<CalibrationPage />} />
                      <Route path="/analytics" element={<SafetyAnalyticsPage />} />
                      <Route path="/sessions" element={<SessionHistoryPage />} />
                      <Route path="/sessions/:sessionId" element={<SessionDetailPage />} />
                      <Route path="/incidents" element={<IncidentHistoryPage />} />
                      <Route path="/rest-activity" element={<SnakeGamePage />} />
                      <Route path="/settings" element={<SettingsPage />} />
                    </Route>
                  </Route>

                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </Suspense>
            </BrowserRouter>
          </AuthProvider>
        </ToastProvider>
      </QueryClientProvider>
    </MotionConfig>
  )
}

export default App
