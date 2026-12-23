import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Clock,
  Gamepad2,
  LayoutDashboard,
  LogOut,
  Menu,
  Settings,
  ShieldAlert,
  Sliders,
  Users,
  X,
} from 'lucide-react'
import * as React from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'

import { healthApi, monitoringApi } from '@/api/endpoints'
import { BrandLogo } from '@/components/common/BrandLogo'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useToast } from '@/components/ui/toast'
import { useAuth } from '@/context/AuthContext'
import { cn } from '@/lib/utils'

interface NavItem {
  to: string
  label: string
  icon: React.ComponentType<{ className?: string }>
  badge?: string
  group: 'cockpit' | 'analytics'
}

const NAV_ITEMS: NavItem[] = [
  { to: '/dashboard', label: 'Overview', icon: LayoutDashboard, group: 'cockpit' },
  { to: '/monitoring', label: 'Live Monitoring', icon: Activity, group: 'cockpit' },
  { to: '/drivers', label: 'Driver Profiles', icon: Users, group: 'cockpit' },
  { to: '/calibration', label: 'Calibration', icon: Sliders, group: 'cockpit' },
  { to: '/rest-activity', label: 'Snake Challenge', icon: Gamepad2, badge: 'Break', group: 'cockpit' },
  { to: '/analytics', label: 'Safety Analytics', icon: BarChart3, group: 'analytics' },
  { to: '/sessions', label: 'Session History', icon: Clock, group: 'analytics' },
  { to: '/incidents', label: 'Incident History', icon: ShieldAlert, group: 'analytics' },
  { to: '/settings', label: 'Settings', icon: Settings, group: 'analytics' },
]

const PAGE_TITLES: Record<string, string> = {
  '/dashboard': 'Overview Dashboard',
  '/monitoring': 'Live Driver Monitoring',
  '/drivers': 'Driver Profiles & Enrollment',
  '/calibration': 'Biometric Auth & Calibration',
  '/analytics': 'Safety Analytics',
  '/sessions': 'Session History',
  '/incidents': 'Incident History',
  '/rest-activity': 'DriveGuard Snake Challenge',
  '/settings': 'Account Settings',
}

function getUserInitials(name: string | null | undefined): string {
  if (!name) return 'DG'
  const parts = name.trim().split(/\s+/).filter(Boolean)
  if (parts.length === 0) return 'SD'
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase()
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase()
}

export function AppShell() {
  const { user, logout } = useAuth()
  const { pushToast } = useToast()
  const navigate = useNavigate()
  const location = useLocation()
  const [collapsed, setCollapsed] = React.useState(false)
  const [mobileOpen, setMobileOpen] = React.useState(false)

  const readyQuery = useQuery({
    queryKey: ['backend-ready'],
    queryFn: healthApi.getReadiness,
    refetchInterval: 15000,
    retry: 1,
  })

  const monStatusQuery = useQuery({
    queryKey: ['monitoring-status'],
    queryFn: monitoringApi.status,
    refetchInterval: 8000,
  })

  const pageTitle =
    PAGE_TITLES[location.pathname] ||
    (location.pathname.startsWith('/sessions/') ? 'Session Details' : 'DriveGuard')
  const backendOk = Boolean(readyQuery.data?.ready)
  const activeMonitoring = Boolean(monStatusQuery.data?.active)
  const userInitials = getUserInitials(user?.full_name)

  React.useEffect(() => {
    document.title = `${pageTitle} | DriveGuard`
  }, [pageTitle])

  const handleLogout = async () => {
    await logout()
    pushToast({ title: 'Signed out', description: 'Your session has been revoked.', tone: 'info' })
    navigate('/login')
  }

  const cockpitItems = NAV_ITEMS.filter((i) => i.group === 'cockpit')
  const analyticsItems = NAV_ITEMS.filter((i) => i.group === 'analytics')

  const renderNavItem = (item: NavItem) => {
    const Icon = item.icon
    return (
      <NavLink
        key={item.to}
        to={item.to}
        onClick={() => setMobileOpen(false)}
        title={collapsed ? item.label : undefined}
        className={({ isActive }) =>
          cn(
            'group relative flex items-center justify-between rounded-xl px-3 py-2 text-sm font-medium transition-all duration-150',
            isActive
              ? 'border border-blue-200/80 bg-blue-50 font-semibold text-blue-700 shadow-xs'
              : 'border border-transparent text-slate-600 hover:bg-slate-100/80 hover:text-slate-900',
          )
        }
      >
        {({ isActive }) => (
          <>
            {isActive && (
              <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r bg-blue-600" />
            )}
            <span className="flex min-w-0 items-center gap-3">
              <Icon
                className={cn(
                  'h-4 w-4 shrink-0 transition-colors',
                  isActive ? 'text-blue-600' : 'text-slate-500 group-hover:text-slate-800',
                )}
              />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </span>
            {!collapsed && item.badge && (
              <span className="rounded-md border border-indigo-200/80 bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700">
                {item.badge}
              </span>
            )}
          </>
        )}
      </NavLink>
    )
  }

  const navContent = (
    <div className="flex h-full flex-col bg-white">
      <div className="flex h-[72px] shrink-0 items-center justify-between gap-1 border-b border-slate-200 px-3">
        <NavLink to="/dashboard" onClick={() => setMobileOpen(false)} className="min-w-0">
          <BrandLogo collapsed={collapsed} size="sidebar" />
        </NavLink>
        <button
          type="button"
          onClick={() => setCollapsed((c) => !c)}
          className="hidden shrink-0 rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 lg:inline-flex"
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
        </button>
      </div>

      <nav className="min-h-0 flex-1 space-y-3 overflow-y-auto px-3 py-3" aria-label="Main navigation">
        <div className="space-y-0.5">
          {!collapsed && (
            <p className="px-3 pb-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Monitoring &amp; Safety
            </p>
          )}
          {cockpitItems.map(renderNavItem)}
        </div>

        <div className="space-y-0.5 border-t border-slate-200 pt-3">
          {!collapsed && (
            <p className="px-3 pb-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Analytics &amp; Account
            </p>
          )}
          {analyticsItems.map(renderNavItem)}
        </div>
      </nav>

      <div className="shrink-0 border-t border-slate-200 bg-slate-50/50 p-3">
        {!collapsed && user && (
          <Link
            to="/settings"
            onClick={() => setMobileOpen(false)}
            className="mb-2 flex items-center gap-2.5 rounded-xl border border-slate-200 bg-white px-2.5 py-2 shadow-xs transition-colors hover:border-blue-200 hover:bg-blue-50/30"
          >
            <div className="sd-brand-gradient flex h-8 w-8 min-h-8 min-w-8 shrink-0 items-center justify-center rounded-full text-xs font-bold text-white">
              {userInitials}
            </div>
            <div className="min-w-0">
              <p className="truncate text-xs font-semibold text-slate-900">{user.full_name}</p>
              <p className="truncate text-[11px] text-slate-500">{user.email}</p>
            </div>
          </Link>
        )}
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => void handleLogout()}
          className={cn(
            'w-full justify-start text-slate-600 hover:bg-red-50 hover:text-red-700',
            collapsed && 'justify-center px-0',
          )}
        >
          <LogOut className="h-4 w-4 shrink-0" />
          {!collapsed && <span>Sign out</span>}
        </Button>
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      {/* Desktop Sidebar */}
      <aside
        className={cn(
          'hidden shrink-0 border-r border-slate-200 bg-white transition-all duration-200 lg:block',
          collapsed ? 'w-[74px]' : 'w-64',
        )}
      >
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40 backdrop-blur-[1px]"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex h-full w-68 flex-col bg-white shadow-xl">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation menu"
            >
              <X className="h-4 w-4" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 min-h-[64px] items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-2.5 backdrop-blur-md sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <Button
              type="button"
              variant="outline"
              size="icon"
              onClick={() => setMobileOpen(true)}
              className="shrink-0 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-4 w-4" />
            </Button>
            <div className="min-w-0">
              <h1 className="truncate text-base font-bold tracking-tight text-slate-900 sm:text-lg">
                {pageTitle}
              </h1>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2.5">
            {activeMonitoring && (
              <Link to="/monitoring" className="hidden sm:inline-flex">
                <Badge variant="low" className="cursor-pointer hover:bg-emerald-100">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
                  Monitoring Active
                </Badge>
              </Link>
            )}
            <Badge variant={readyQuery.isLoading ? 'neutral' : backendOk ? 'primary' : 'critical'}>
              <span
                className={cn(
                  'h-1.5 w-1.5 rounded-full',
                  readyQuery.isLoading
                    ? 'animate-pulse bg-slate-400'
                    : backendOk
                      ? 'bg-blue-600'
                      : 'bg-red-500',
                )}
              />
              {readyQuery.isLoading
                ? 'Checking API'
                : backendOk
                  ? 'System Ready'
                  : 'Backend Offline'}
            </Badge>
            {user && (
              <Link
                to="/settings"
                className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50 py-1 pr-3 pl-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-blue-200 hover:bg-blue-50/50 md:flex"
              >
                <span className="sd-brand-gradient flex h-6 w-6 min-h-6 min-w-6 shrink-0 items-center justify-center rounded-full text-[10px] font-bold text-white">
                  {userInitials}
                </span>
                <span className="max-w-36 truncate">{user.full_name}</span>
              </Link>
            )}
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-5 lg:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
