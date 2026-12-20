import { useEffect, useRef, useState } from 'react';
import { Link, Outlet, useLocation } from 'react-router-dom';
import {
  Activity, ArrowUpRight, BookOpen, Bot, Box, ChartNoAxesCombined, ChevronDown, ChevronRight,
  Cpu, Database, Layers3, LayoutDashboard, Menu, Moon, PanelLeft, ScrollText, Settings,
  SquareTerminal, Sun, X, type LucideIcon,
} from 'lucide-react';
import { RuntimeProvider, useRuntime } from '../api/runtime';
import { Star } from './Star';
import './layout.css';

interface Module {
  to: string;
  label: string;
  icon: LucideIcon;
  pages?: [string, string][];
}

const groups: { name: string; items: Module[] }[] = [
  { name: 'Workspace', items: [
    { to: '/', label: 'Overview', icon: LayoutDashboard },
    { to: '/playground', label: 'Inference Playground', icon: SquareTerminal },
    { to: '/scheduler', label: 'Adaptive Scheduler', icon: Layers3, pages: [
      ['/scheduler', 'Live Scheduler'], ['/adaptive-batching', 'Adaptive Batching'],
    ] },
  ] },
  { name: 'Infrastructure', items: [
    { to: '/profiler', label: 'Hardware & GPU', icon: Cpu },
    { to: '/kv-cache', label: 'KV-Cache Explorer', icon: Database },
    { to: '/models', label: 'Model Management', icon: Box, pages: [
      ['/models', 'Model Laboratory'], ['/training', 'Training & Fine-Tuning'],
    ] },
  ] },
  { name: 'Intelligence', items: [
    { to: '/benchmarking', label: 'Benchmarking', icon: ChartNoAxesCombined, pages: [
      ['/benchmarking', 'Benchmarking'], ['/datasets', 'Dataset Explorer'], ['/comparison', 'Performance Comparison'],
    ] },
    { to: '/agent', label: 'Optimization Agent', icon: Bot },
  ] },
  { name: 'System', items: [
    { to: '/logs', label: 'Live Logs', icon: ScrollText },
    { to: '/research', label: 'Documentation', icon: BookOpen },
    { to: '/settings', label: 'Settings', icon: Settings },
  ] },
];

const modes: Record<string, string> = {
  live_inference: 'Live inference',
  discrete_event_simulation: 'Simulation',
  measured_trace_replay: 'Trace replay',
};

function SystemStatus() {
  const { status, error } = useRuntime();
  const mode = status ? modes[status.execution_mode] ?? status.execution_mode : error ? 'Disconnected' : 'Connecting…';
  return <div className="system-status" title={mode}>
    <div><Activity size={17} /><strong>{mode}</strong></div>
    <span>HARP-Batch v2 <span aria-hidden="true">·</span> {status?.device?.toUpperCase() ?? '—'}</span>
  </div>;
}

function WorkerHealth() {
  const { status, error } = useRuntime();
  return <div className="health" data-running={status?.running}>
    <i />{error ? 'Disconnected' : !status ? 'Connecting…' : status.running ? 'Worker healthy' : 'Worker stopped'}
  </div>;
}

function StatusError() {
  const { error } = useRuntime();
  return error && <div className="connection-error" role="alert">Runtime unavailable — {error.message}</div>;
}

function Navigation({ active, close }: { active: Module; close?: () => void }) {
  const pathname = useLocation().pathname.toLowerCase().replace(/\/+$/, '') || '/';
  const [expanded, setExpanded] = useState<string>();
  return <>
    <div className="atlas-brand">
      <Star size={40} />
      <div><strong>ATLAS</strong><small>Inference Systems</small></div>
      {close && <button aria-label="Close navigation" onClick={close}><X size={18} /></button>}
    </div>
    <nav className="primary-nav" aria-label="Primary">
      {groups.map(({ name, items }) => <div key={name}>
        <h2>{name}</h2>
        {items.map(({ to, label, icon: Icon, pages }) => {
          const open = expanded === to;
          return <div key={to}>
            <div className="nav-entry" data-selected={active.to === to}>
              <Link to={to} title={label} aria-label={label} aria-current={pathname === to ? 'page' : undefined}
                onClick={() => { setExpanded(undefined); close?.(); }}>
                <Icon size={18} strokeWidth={1.65} /><span>{label}</span>
              </Link>
              {pages && <button aria-label={`${label} pages`} aria-expanded={open}
                onClick={() => setExpanded(open ? undefined : to)}><ChevronDown size={14} /></button>}
            </div>
            {pages && <div hidden={!open} className="nav-pages">
              {pages.map(([path, title]) => <Link key={path} to={path} onClick={close}
                aria-current={pathname === path ? 'page' : undefined}>{title}</Link>)}
            </div>}
          </div>;
        })}
      </div>)}
    </nav>
    <SystemStatus />
  </>;
}

export function Layout() {
  const pathname = useLocation().pathname.toLowerCase().replace(/\/+$/, '') || '/';
  const [dark, setDark] = useState(() => localStorage.getItem('atlas_theme') === 'dark');
  const [collapsed, setCollapsed] = useState(false);
  const [mobile, setMobile] = useState(false);
  const drawer = useRef<HTMLDialogElement>(null);
  const matches = (item: Module) => item.to === pathname || item.pages?.some(([path]) => path === pathname);
  const group = groups.find(g => g.items.some(matches)) ?? groups[0];
  const active = group.items.find(matches) ?? group.items[0];
  useEffect(() => {
    if (mobile) drawer.current?.showModal();
  }, [mobile]);
  const overview = active.to === '/';
  const playground = active.to === '/playground';
  const scheduler = active.to === '/scheduler';
  const workspace = !overview && !playground;

  useEffect(() => {
    if (pathname !== '/adaptive-batching') document.documentElement.scrollTop = 0;
  }, [pathname]);

  useEffect(() => {
    localStorage.setItem('atlas_theme', dark ? 'dark' : 'light');
  }, [dark]);

  return (
    <RuntimeProvider monitor={overview || playground || scheduler}>
      <div className={`atlas ${dark ? 'dark' : ''} ${playground || workspace ? 'forest' : ''} ${collapsed ? 'compact' : ''}`}>
        <aside className="atlas-sidebar desktop-nav"><Navigation active={active} /></aside>
        <dialog ref={drawer} onClose={() => setMobile(false)} className="mobile-nav" aria-label="Navigation"
          onClick={e => { if (e.target === drawer.current) drawer.current?.close(); }}>
          <div className="atlas-sidebar">
            {mobile && <Navigation active={active} close={() => drawer.current?.close()} />}
          </div>
        </dialog>
        <div className="atlas-content">
          <header className="atlas-toolbar">
            <div className="atlas-crumb">
              <button className="collapse-nav" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                onClick={() => setCollapsed(!collapsed)}><PanelLeft size={18} /></button>
              <button className="open-nav" aria-label="Open navigation" onClick={() => setMobile(true)}><Menu size={20} /></button>
              <span>{group.name}</span><ChevronRight size={13} /><strong>{active.label}</strong>
            </div>
            <div className="atlas-controls">
              <WorkerHealth />
              <div role="group" aria-label="Theme" className="theme-switch">
                <button aria-label="Light" aria-pressed={!dark} onClick={() => setDark(false)}><Sun size={15}/><span>Light</span></button>
                <button aria-label="Dark" aria-pressed={dark} onClick={() => setDark(true)}><Moon size={15}/><span>Dark</span></button>
              </div>
            </div>
          </header>
          <main className={workspace ? 'atlas-main workspace-main' : 'atlas-main'}>
            {(overview || playground) && <div className="page-intro">
              <div>
                <h1>{overview ? 'Platform Overview' : 'Live Inference Playground'}</h1>
                <p>{overview ? 'Real-time inference intelligence and resource orchestration.' :
                  'Concurrent execution and real-time inference intelligence.'}</p>
              </div>
              {overview && <Link to="/playground">Live Inference Playground <ArrowUpRight size={16} /></Link>}
            </div>}
            <StatusError />
            <Outlet />
          </main>
        </div>
      </div>
    </RuntimeProvider>
  );
}
