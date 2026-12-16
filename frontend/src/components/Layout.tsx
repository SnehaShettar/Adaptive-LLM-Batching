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
  Layers,
  LayoutDashboard,
  Menu,
  Moon,
  Play,
  ScrollText,
  Settings,
  Sliders,
  Sun,
  X,
} from 'lucide-react';
import { apiFetch, StatusSnapshot } from '../api/client';
import { StatusPill } from './GlassUI';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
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
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem('ab_theme');
    return saved ? saved === 'dark' : true;
  });
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('ab_theme', dark ? 'dark' : 'light');
  }, [dark]);

  const { data: status } = useQuery<StatusSnapshot>({
    queryKey: ['status'],
    queryFn: () => apiFetch<StatusSnapshot>('/api/v1/status'),
    refetchInterval: 1500,
  });

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-200/70 px-4 py-4 dark:border-slate-800/80">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-600 text-xs font-bold text-white">
              AB
            </div>
            <span className="text-base font-semibold tracking-tight text-slate-900 dark:text-white">
              AdaptiveBatch
            </span>
          </div>
          <div className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">Studio · HARP-Batch v2</div>
        </div>
        <button
          onClick={() => setMobileOpen(false)}
          className="rounded-md p-1 text-slate-500 hover:bg-slate-200/50 lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-0.5 overflow-y-auto px-2.5 py-3">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                isActive
                  ? 'bg-teal-600/15 text-teal-700 dark:bg-teal-500/20 dark:text-teal-300'
                  : 'text-slate-600 hover:bg-slate-200/60 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/60 dark:hover:text-slate-100'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-slate-200/70 p-3 text-xs text-slate-500 dark:border-slate-800/80 dark:text-slate-400">
        <div className="flex items-center justify-between">
          <span>Branch</span>
          <span className="font-mono text-slate-700 dark:text-slate-300">version/Bhoomi</span>
        </div>
        <div className="mt-1 flex items-center justify-between">
          <span>Device</span>
          <span className="font-mono text-slate-700 dark:text-slate-300">{status?.device ?? '—'}</span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="studio-bg flex min-h-screen text-slate-900 dark:text-slate-100">
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-200/80 bg-white/75 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-950/75 lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-950/50 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-64 bg-white dark:bg-slate-950">{navContent}</aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200/80 bg-white/70 px-4 py-2.5 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-950/70 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 dark:border-slate-800 dark:text-slate-300 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <StatusPill tone="emerald">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              MODE: {status?.execution_mode === 'live_inference' ? 'LIVE WALL-CLOCK INFERENCE' : status?.execution_mode ?? 'CONNECTING'}
            </StatusPill>
            <StatusPill tone="sky">Policy: {status?.scheduler ?? '—'}</StatusPill>
            <StatusPill tone="indigo">Model: {status?.model_id ?? '—'}</StatusPill>
            {status?.fallback_active && (
              <StatusPill tone="amber">Predictor Fallback: {status.predictor}</StatusPill>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setDark((d) => !d)}
              className="flex items-center gap-1.5 rounded-lg border border-slate-200/80 bg-white/60 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-200 dark:hover:bg-slate-800"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              <span>{dark ? 'Light' : 'Dark'}</span>
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
