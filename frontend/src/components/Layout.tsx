import React, { useEffect, useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  BarChart3,
  BookOpen,
  Bot,
  Cpu,
  Database,
  FlaskConical,
  Gauge,
  GraduationCap,
  Grid3X3,
  Layers,
  LayoutDashboard,
  Menu,
  Palette,
  Play,
  ScrollText,
  Settings,
  Sliders,
  X,
} from 'lucide-react';
import { apiFetch, StatusSnapshot } from '../api/client';
import { StatusPill } from './GlassUI';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/gpu-results', label: 'GPU Results · V3', icon: BarChart3 },
  { to: '/playground', label: 'Live Inference Playground', icon: Play },
  { to: '/scheduler', label: 'Live Scheduler', icon: Layers },
  { to: '/adaptive-batching', label: 'Adaptive Batching', icon: Sliders },
  { to: '/kv-cache', label: 'KV-Cache Explorer', icon: Cpu },
  { to: '/models', label: 'Model Laboratory', icon: FlaskConical },
  { to: '/training', label: 'Training & Fine-Tuning', icon: GraduationCap },
  { to: '/datasets', label: 'Dataset Explorer', icon: Database },
  { to: '/benchmarking', label: 'Benchmarking', icon: Gauge },
  { to: '/comparison', label: 'Performance Comparison', icon: BarChart3 },
  { to: '/profiler', label: 'Hardware Profiler', icon: Activity },
  { to: '/agent', label: 'Optimization Agent', icon: Bot },
  { to: '/research', label: 'Research & Architecture', icon: BookOpen },
  { to: '/logs', label: 'Live Logs', icon: ScrollText },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export function Layout() {
  const [theme, setTheme] = useState<'grid' | 'pastel'>(() => {
    const saved = localStorage.getItem('atlas_theme');
    return saved === 'pastel' ? 'pastel' : 'grid';
  });
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.remove('dark');
    localStorage.setItem('atlas_theme', theme);
  }, [theme]);

  const { data: status } = useQuery<StatusSnapshot>({
    queryKey: ['status'],
    queryFn: () => apiFetch<StatusSnapshot>('/api/v1/status'),
    refetchInterval: 1500,
  });

  const isPastel = theme === 'pastel';

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-300/70 px-4 py-4">
        <div>
          <div className="flex items-center gap-2.5">
            <div
              className={`flex h-8 w-8 items-center justify-center rounded-xl text-sm font-bold text-white shadow-sm ${
                isPastel ? 'bg-gradient-to-br from-violet-500 to-teal-400' : 'bg-slate-900'
              }`}
            >
              A
            </div>
            <span className="text-xl font-bold tracking-tight text-slate-900">ATLAS</span>
          </div>
          <div className="mt-1 text-xs leading-snug text-slate-600">
            Adaptive Token-aware LLM Allocation &amp; Scheduling
          </div>
        </div>
        <button
          onClick={() => setMobileOpen(false)}
          className="rounded-md p-1 text-slate-600 hover:bg-slate-200/60 lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-3">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-[15px] font-medium transition-colors ${
                isActive
                  ? isPastel
                    ? 'bg-violet-200/75 text-violet-950 shadow-sm'
                    : 'bg-slate-900/10 text-slate-950 font-semibold shadow-sm'
                  : 'text-slate-700 hover:bg-white/70 hover:text-slate-950'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-slate-300/70 p-3.5 text-sm text-slate-600">
        <div className="flex items-center justify-between">
          <span>Branch</span>
          <span className="font-mono font-medium text-slate-800">version/Bhoomi</span>
        </div>
        <div className="mt-1 flex items-center justify-between">
          <span>Device</span>
          <span className="font-mono font-medium text-slate-800">{status?.device ?? '—'}</span>
        </div>
      </div>
    </div>
  );

  return (
    <div
      className={`flex min-h-screen text-slate-900 ${
        isPastel ? 'atlas-bg-pastel theme-pastel' : 'atlas-bg-grid theme-grid'
      }`}
    >
      {/* Desktop glass sidebar */}
      <aside className="hidden w-72 shrink-0 border-r border-slate-300/70 bg-white/60 backdrop-blur-xl lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/30 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-72 bg-white/95 backdrop-blur-xl">{navContent}</aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-300/70 bg-white/65 px-4 py-3 backdrop-blur-xl sm:px-6">
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-300 bg-white/70 p-2 text-slate-700 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <StatusPill tone="emerald">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
              MODE: {status?.execution_mode === 'live_inference' ? 'LIVE WALL-CLOCK INFERENCE' : status?.execution_mode ?? 'CONNECTING'}
            </StatusPill>
            <StatusPill tone="sky">Policy: {status?.scheduler ?? '—'}</StatusPill>
            <StatusPill tone="indigo">Model: {status?.model_id ?? '—'}</StatusPill>
            <StatusPill tone={status?.fallback_active ? 'amber' : 'emerald'}>
              Predictor: {status?.predictor ?? '—'}
            </StatusPill>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setTheme((t) => (t === 'grid' ? 'pastel' : 'grid'))}
              className="flex items-center gap-2 rounded-xl border border-slate-300/80 bg-white/75 px-3.5 py-2 text-sm font-semibold text-slate-800 shadow-sm hover:bg-white"
              aria-label="Toggle theme"
            >
              {isPastel ? <Grid3X3 className="h-4 w-4 text-slate-700" /> : <Palette className="h-4 w-4 text-violet-600" />}
              <span>{isPastel ? 'Cool White Grid' : 'Pastel Pop'}</span>
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1480px] flex-1 p-5 sm:p-7">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
