import { motion } from 'framer-motion'
import {
  Activity,
  ArrowRight,
  BarChart3,
  BellRing,
  BrainCircuit,
  Camera,
  Eye,
  Gamepad2,
  Lock,
  ShieldCheck,
  SlidersHorizontal,
  Smartphone,
  UserCheck,
} from 'lucide-react'
import { Link } from 'react-router-dom'

import { BrandLogo } from '@/components/common/BrandLogo'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useAuth } from '@/context/AuthContext'

const HERO_HIGHLIGHTS = [
  {
    icon: Lock,
    title: 'Local-First Privacy',
    detail: 'No raw webcam video saved on disk. Sessions stay inside your workspace.',
    tint: 'border-blue-100 bg-blue-50 text-blue-600',
    labelColor: 'text-blue-700',
  },
  {
    icon: SlidersHorizontal,
    title: 'Personalized AI',
    detail: 'Calibrated to each driver’s open-eye and neutral posture baselines.',
    tint: 'border-indigo-100 bg-indigo-50 text-indigo-600',
    labelColor: 'text-indigo-700',
  },
  {
    icon: Gamepad2,
    title: 'Interactive Rest',
    detail: 'Includes a 10-point head-controlled Snake break game when safely parked.',
    tint: 'border-sky-100 bg-sky-50 text-sky-600',
    labelColor: 'text-sky-700',
  },
] as const

const CORE_CAPABILITIES = [
  {
    icon: Eye,
    title: 'Real-Time Fatigue & Drowsiness Awareness',
    description:
      'Tracks eye-closure patterns, blink timing, prolonged eye closure, and repeated yawning relative to your own calibrated resting baseline.',
    tag: 'Fatigue Signals',
    tint: 'bg-blue-50 text-blue-600 border-blue-100',
  },
  {
    icon: Activity,
    title: 'Attention & Head-Pose Tracking',
    description:
      'Monitors sustained looking away, downward head nodding, and driver visibility so prolonged distraction stands out from normal mirror checks.',
    tag: 'Attention Proxy',
    tint: 'bg-indigo-50 text-indigo-600 border-indigo-100',
  },
  {
    icon: Smartphone,
    title: 'Context-Aware Phone Activity',
    description:
      'Pairs lightweight camera object detection with facial proximity and motion over time to tell a visible phone apart from likely usage.',
    tag: 'Phone Usage',
    tint: 'bg-sky-50 text-sky-600 border-sky-100',
  },
  {
    icon: UserCheck,
    title: 'Biometric Sign-In & Liveness Check',
    description:
      'Verifies the enrolled driver with facial matching plus randomized blink and head-turn prompts before launching a monitoring session.',
    tag: 'Identity Gate',
    tint: 'bg-emerald-50 text-emerald-700 border-emerald-100',
  },
  {
    icon: SlidersHorizontal,
    title: 'Personalized Driver Calibration',
    description:
      'Records each driver’s natural open-eye, resting-mouth, and forward head posture in seconds so thresholds fit individual geometry.',
    tag: 'Adaptive Baseline',
    tint: 'bg-violet-50 text-violet-700 border-violet-100',
  },
  {
    icon: BrainCircuit,
    title: 'Explainable Risk Fusion',
    description:
      'Combines fatigue, attention, and phone cues into a transparent assessment with clear contributing factors and live tracking-health status.',
    tag: 'Multi-Signal',
    tint: 'bg-blue-50 text-blue-700 border-blue-100',
  },
  {
    icon: BellRing,
    title: 'Prioritized Safety & Rest Alerts',
    description:
      'Surfaces critical warnings immediately with optional audio cues, escalation tracking, break reporting, and cooldown reassessment.',
    tag: 'Interventions',
    tint: 'bg-amber-50 text-amber-700 border-amber-100',
  },
  {
    icon: Gamepad2,
    title: 'Head-Controlled Snake Break Game',
    description:
      'After a rest prompt while safely parked, enjoy an interactive 10-point break guided smoothly by gentle head turns instead of screen taps.',
    tag: 'Rest Activity',
    tint: 'bg-indigo-50 text-indigo-700 border-indigo-100',
  },
  {
    icon: BarChart3,
    title: 'Session & Incident Analytics',
    description:
      'Inspect risk trends, non-overlapping monitoring coverage, alert logs, and CSV exports across persistent local driving sessions.',
    tag: 'Historical Review',
    tint: 'bg-sky-50 text-sky-700 border-sky-100',
  },
] as const

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Create Account & Profile',
    detail:
      'Create an account, register a driver profile with explicit biometric consent, and store facial templates locally.',
  },
  {
    step: '02',
    title: 'Calibrate Your Baselines',
    detail:
      'Complete quick natural-gaze calibration runs for eye closure, mouth movement, and neutral head alignment.',
  },
  {
    step: '03',
    title: 'Verify Identity & Monitor',
    detail:
      'Pass a fresh two-step liveness check, then view live risk telemetry, alerts, and camera health in real time.',
  },
  {
    step: '04',
    title: 'Take Breaks & Review History',
    detail:
      'Report rest breaks, optionally play the parked Snake break challenge, and inspect saved session analytics.',
  },
] as const

const VISUAL_PILLARS = [
  { icon: UserCheck, label: 'Face & Liveness Gate', tone: 'text-blue-700 bg-blue-50 border-blue-100' },
  { icon: Eye, label: 'EAR · MAR · PERCLOS', tone: 'text-indigo-700 bg-indigo-50 border-indigo-100' },
  { icon: Activity, label: 'Head Pose & Nods', tone: 'text-sky-700 bg-sky-50 border-sky-100' },
  { icon: Smartphone, label: 'Spatial Phone Detection', tone: 'text-violet-700 bg-violet-50 border-violet-100' },
] as const

function SafetyHeroVisual() {
  return (
    <div className="relative mx-auto w-full max-w-md lg:max-w-none">
      <div className="pointer-events-none absolute -inset-4 rounded-3xl bg-gradient-to-br from-blue-500/12 via-indigo-500/10 to-sky-400/12 blur-2xl" />
      <div className="sd-cockpit-grid relative overflow-hidden rounded-2xl border border-slate-200/90 bg-white/95 p-5 shadow-xl shadow-blue-950/5 sm:p-6">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200/80 bg-blue-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700">
            <ShieldCheck className="h-3.5 w-3.5" />
            Proactive Protection Architecture
          </span>
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <span className="h-2 w-2 rounded-full bg-emerald-500 motion-safe:animate-pulse" />
            On-Device CPU
          </span>
        </div>

        {/* Lightweight Driver-Safety SVG Schematic */}
        <div className="relative my-5 flex items-center justify-center">
          <div className="relative flex h-56 w-56 items-center justify-center sm:h-64 sm:w-64">
            {/* Subtle outer rotating optical ring */}
            <svg
              viewBox="0 0 240 240"
              className="absolute inset-0 h-full w-full text-blue-200 motion-safe:animate-[spin_36s_linear_infinite]"
              aria-hidden="true"
            >
              <circle
                cx="120"
                cy="120"
                r="108"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeDasharray="8 8"
              />
              <circle
                cx="120"
                cy="120"
                r="86"
                fill="none"
                stroke="#c7d2fe"
                strokeWidth="1.25"
                strokeDasharray="4 10"
              />
            </svg>

            {/* Static In-Cabin Safety Geometry + Shield & Steering Arcs */}
            <svg
              viewBox="0 0 240 240"
              className="relative h-full w-full"
              role="img"
              aria-label="DriveGuard proactive driver safety shield and vision alignment illustration"
            >
              <defs>
                <linearGradient id="dgHeroGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#2563eb" />
                  <stop offset="55%" stopColor="#4f46e5" />
                  <stop offset="100%" stopColor="#0284c7" />
                </linearGradient>
                <radialGradient id="dgGlow" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stopColor="#dbeafe" stopOpacity="0.85" />
                  <stop offset="100%" stopColor="#eff6ff" stopOpacity="0" />
                </radialGradient>
              </defs>

              <circle cx="120" cy="120" r="82" fill="url(#dgGlow)" />

              {/* Subtle steering wheel & cabin horizon silhouette */}
              <circle
                cx="120"
                cy="132"
                r="52"
                fill="none"
                stroke="#94a3b8"
                strokeOpacity="0.35"
                strokeWidth="5"
              />
              <path
                d="M74 132 H166 M120 132 V180"
                stroke="#94a3b8"
                strokeOpacity="0.35"
                strokeWidth="4.5"
                strokeLinecap="round"
              />

              {/* Optical framing brackets */}
              <path
                d="M52 72 V54 H70 M188 72 V54 H170 M52 168 V186 H70 M188 168 V186 H170"
                fill="none"
                stroke="#3b82f6"
                strokeOpacity="0.55"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Protective Center Shield */}
              <path
                d="M120 68 L156 83 V114 C156 139 140 159 120 168 C100 159 84 139 84 114 V83 Z"
                fill="url(#dgHeroGrad)"
              />
              <path
                d="M107 116 L116 125 L135 106"
                fill="none"
                stroke="#ffffff"
                strokeWidth="5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Corner sensor nodes */}
              <circle cx="52" cy="54" r="3.5" fill="#2563eb" />
              <circle cx="188" cy="54" r="3.5" fill="#4f46e5" />
              <circle cx="52" cy="186" r="3.5" fill="#0284c7" />
              <circle cx="188" cy="186" r="3.5" fill="#2563eb" />
            </svg>
          </div>
        </div>

        {/* Conceptual Signal Pillars (no fabricated numbers or fake telemetry) */}
        <div className="grid grid-cols-2 gap-2.5">
          {VISUAL_PILLARS.map((pillar) => {
            const Icon = pillar.icon
            return (
              <div
                key={pillar.label}
                className="flex items-center gap-2 rounded-xl border border-slate-200/80 bg-slate-50/75 px-3 py-2"
              >
                <span
                  className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${pillar.tone}`}
                >
                  <Icon className="h-3.5 w-3.5" />
                </span>
                <span className="truncate text-[11px] font-semibold text-slate-700">
                  {pillar.label}
                </span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

export function LandingPage() {
  const { isAuthenticated } = useAuth()

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900">
      <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 shadow-[0_1px_12px_-4px_rgba(15,23,42,0.06)] backdrop-blur-md">
        <div className="mx-auto flex h-[76px] max-w-7xl items-center justify-between gap-3 px-4 sm:h-[78px] sm:px-6 lg:px-8">
          <Link to="/" className="min-w-0 shrink focus-visible:outline-none">
            <BrandLogo size="header" />
          </Link>

          <nav
            aria-label="Landing navigation"
            className="hidden items-center gap-7 whitespace-nowrap lg:flex"
          >
            <a
              href="#capabilities"
              className="text-[15px] font-semibold text-slate-600 transition-colors duration-150 hover:text-blue-600 lg:text-base"
            >
              Capabilities
            </a>
            <a
              href="#workflow"
              className="text-[15px] font-semibold text-slate-600 transition-colors duration-150 hover:text-blue-600 lg:text-base"
            >
              How DriveGuard Works
            </a>
          </nav>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            {isAuthenticated ? (
              <Button
                variant="brand"
                size="default"
                asChild
                className="h-10 rounded-xl px-4 text-sm font-semibold shadow-md shadow-blue-600/20 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg hover:shadow-blue-600/25 sm:h-11 sm:px-5 sm:text-[15px]"
              >
                <Link to="/dashboard">
                  Open Dashboard
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </Button>
            ) : (
              <>
                <Button
                  variant="ghost"
                  size="default"
                  asChild
                  className="hidden h-10 px-4 text-[15px] font-semibold text-slate-700 hover:bg-slate-100 hover:text-slate-900 sm:inline-flex"
                >
                  <Link to="/login">Sign in</Link>
                </Button>
                <Button
                  variant="brand"
                  size="default"
                  asChild
                  className="h-10 rounded-xl px-4 text-sm font-semibold shadow-md shadow-blue-600/20 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg hover:shadow-blue-600/25 sm:h-11 sm:px-5 sm:text-[15px]"
                >
                  <Link to="/register">
                    Get Started
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                </Button>
              </>
            )}
          </div>
        </div>
      </header>

      <main>
        {/* Hero */}
        <section className="sd-hero-mesh relative overflow-hidden border-b border-slate-200">
          <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 sm:py-10 lg:px-8 lg:py-12">
            <div className="grid items-center gap-8 lg:grid-cols-12 lg:gap-10">
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3 }}
                className="flex min-w-0 flex-col items-start text-left lg:col-span-7"
              >
                <Badge variant="primary" className="mb-3.5 px-3 py-1">
                  <Camera className="h-3.5 w-3.5 shrink-0" />
                  <span>Real-Time In-Cabin AI · Runs Locally on CPU</span>
                </Badge>

                <h1 className="text-3xl font-extrabold tracking-tight text-slate-900 sm:text-5xl lg:leading-[1.1]">
                  Proactive Driver Safety,{' '}
                  <span className="sd-gradient-text">Built for Everyday Hardware</span>
                </h1>

                <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-600 sm:text-base">
                  DriveGuard unifies biometric identity verification, personalized fatigue and
                  attention tracking, phone-activity cues, and prioritized rest alerts inside one
                  explainable safety system.
                </p>

                <div className="mt-6 flex flex-wrap items-center gap-3">
                  {isAuthenticated ? (
                    <>
                      <Button
                        variant="brand"
                        size="lg"
                        asChild
                        className="rounded-xl shadow-md shadow-blue-600/20 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg"
                      >
                        <Link to="/monitoring">
                          Launch Live Monitoring
                          <ArrowRight className="h-4 w-4" />
                        </Link>
                      </Button>
                      <Button variant="outline" size="lg" asChild className="rounded-xl bg-white">
                        <Link to="/dashboard">Open Dashboard</Link>
                      </Button>
                    </>
                  ) : (
                    <>
                      <Button
                        variant="brand"
                        size="lg"
                        asChild
                        className="rounded-xl shadow-md shadow-blue-600/20 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg"
                      >
                        <Link to="/register">
                          Create Free Account
                          <ArrowRight className="h-4 w-4" />
                        </Link>
                      </Button>
                      <Button variant="outline" size="lg" asChild className="rounded-xl bg-white">
                        <Link to="/login">Sign In</Link>
                      </Button>
                    </>
                  )}
                </div>

                <div className="mt-7 grid w-full grid-cols-1 gap-3.5 sm:grid-cols-3">
                  {HERO_HIGHLIGHTS.map((item) => {
                    const Icon = item.icon
                    return (
                      <div
                        key={item.title}
                        className="flex h-full flex-col rounded-xl border border-slate-200/90 bg-white/95 p-4 shadow-xs transition-all duration-150 hover:border-blue-200 hover:shadow-sm"
                      >
                        <div className="flex items-center gap-2.5">
                          <span
                            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${item.tint}`}
                          >
                            <Icon className="h-4 w-4" />
                          </span>
                          <p className={`text-xs font-bold tracking-tight ${item.labelColor}`}>
                            {item.title}
                          </p>
                        </div>
                        <p className="mt-2.5 text-xs leading-relaxed text-slate-600">
                          {item.detail}
                        </p>
                      </div>
                    )
                  })}
                </div>
              </motion.div>

              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35, delay: 0.05 }}
                className="min-w-0 lg:col-span-5"
              >
                <SafetyHeroVisual />
              </motion.div>
            </div>
          </div>
        </section>

        {/* Capabilities */}
        <section id="capabilities" className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-14 lg:px-8">
          <div className="mb-8 max-w-2xl space-y-2">
            <Badge variant="indigo">Platform Capabilities</Badge>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Complete Driver Safety Monitoring Suite
            </h2>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Built around an auditable computer-vision pipeline with live telemetry, persistent
              session history, and safety-first alerting policies.
            </p>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 sm:gap-5 lg:grid-cols-3">
            {CORE_CAPABILITIES.map((item) => {
              const Icon = item.icon
              return (
                <Card
                  key={item.title}
                  className="flex h-full flex-col border-slate-200 transition-all duration-150 hover:-translate-y-0.5 hover:border-blue-200 hover:shadow-md"
                >
                  <CardHeader className="flex-1 space-y-2.5 p-5">
                    <div className="flex items-center justify-between gap-2">
                      <div
                        className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border shadow-xs ${item.tint}`}
                      >
                        <Icon className="h-5 w-5" />
                      </div>
                      <Badge variant="neutral">{item.tag}</Badge>
                    </div>
                    <CardTitle className="text-base leading-snug">{item.title}</CardTitle>
                    <CardDescription className="text-xs leading-relaxed text-slate-600">
                      {item.description}
                    </CardDescription>
                  </CardHeader>
                </Card>
              )
            })}
          </div>
        </section>

        {/* How DriveGuard Works */}
        <section id="workflow" className="border-t border-slate-200 bg-white">
          <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-14 lg:px-8">
            <div className="mb-8 max-w-2xl space-y-2">
              <Badge variant="primary">Guided Workflow</Badge>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                How DriveGuard Works
              </h2>
              <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
                Every biometric check and safety evaluation runs locally so live monitoring and
                interventions stay responsive without cloud dependencies.
              </p>
            </div>

            <div className="relative">
              {/* Desktop horizontal connector line behind step numbers */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute top-9 right-12 left-12 hidden h-0.5 bg-gradient-to-r from-blue-200 via-indigo-200 to-sky-200 lg:block"
              />
              <div className="grid gap-4 sm:grid-cols-2 sm:gap-5 lg:grid-cols-4">
                {WORKFLOW_STEPS.map((step, index) => (
                  <div
                    key={step.step}
                    className="relative flex flex-col rounded-xl border border-slate-200 bg-slate-50/75 p-5 shadow-xs transition-all duration-150 hover:border-blue-200 hover:bg-blue-50/30"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="sd-brand-gradient relative z-10 inline-flex h-9 w-9 min-h-9 min-w-9 shrink-0 items-center justify-center rounded-full text-xs font-bold text-white shadow-sm ring-4 ring-white">
                        {step.step}
                      </span>
                      {index < WORKFLOW_STEPS.length - 1 && (
                        <ArrowRight className="h-4 w-4 shrink-0 text-blue-400 lg:hidden" />
                      )}
                    </div>
                    <h3 className="mt-4 text-sm font-semibold text-slate-900">{step.title}</h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{step.detail}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
            <BrandLogo />
            <span className="text-slate-400">
              · Proactive local driver safety monitoring without raw video storage
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-5 whitespace-nowrap">
            <Link to="/login" className="font-semibold text-slate-700 hover:text-blue-600">
              Sign in
            </Link>
            <Link to="/register" className="font-semibold text-slate-700 hover:text-blue-600">
              Create account
            </Link>
          </div>
        </div>
      </footer>
    </div>
  )
}
