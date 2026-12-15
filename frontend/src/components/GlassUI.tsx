import React from 'react';

export function PageHeader({
  title,
  subtitle,
  badge,
  actions,
}: {
  title: string;
  subtitle: string;
  badge?: React.ReactNode;
  actions?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 border-b border-slate-200/80 pb-4 dark:border-slate-800/80 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">{title}</h1>
          {badge}
        </div>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  subtext,
  accent = 'slate',
  icon,
}: {
  label: string;
  value: string | number;
  subtext?: string;
  accent?: 'slate' | 'teal' | 'sky' | 'amber' | 'rose' | 'indigo';
  icon?: React.ReactNode;
}) {
  const accentRing: Record<string, string> = {
    slate: 'text-slate-700 dark:text-slate-200',
    teal: 'text-teal-600 dark:text-teal-400',
    sky: 'text-sky-600 dark:text-sky-400',
    amber: 'text-amber-600 dark:text-amber-400',
    rose: 'text-rose-600 dark:text-rose-400',
    indigo: 'text-indigo-600 dark:text-indigo-400',
  };
  return (
    <div className="glass-panel flex flex-col justify-between p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
          {label}
        </span>
        {icon && <span className="text-slate-400 dark:text-slate-500">{icon}</span>}
      </div>
      <div className={`mt-2 font-mono text-2xl font-semibold ${accentRing[accent]}`}>{value}</div>
      {subtext && <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{subtext}</div>}
    </div>
  );
}

export function StatusPill({
  tone,
  children,
}: {
  tone: 'emerald' | 'sky' | 'amber' | 'rose' | 'slate' | 'indigo';
  children: React.ReactNode;
}) {
  const cls: Record<string, string> = {
    emerald: 'bg-emerald-500/15 text-emerald-700 border-emerald-500/30 dark:text-emerald-300',
    sky: 'bg-sky-500/15 text-sky-700 border-sky-500/30 dark:text-sky-300',
    amber: 'bg-amber-500/15 text-amber-800 border-amber-500/30 dark:text-amber-300',
    rose: 'bg-rose-500/15 text-rose-700 border-rose-500/30 dark:text-rose-300',
    indigo: 'bg-indigo-500/15 text-indigo-700 border-indigo-500/30 dark:text-indigo-300',
    slate: 'bg-slate-500/15 text-slate-700 border-slate-500/30 dark:text-slate-300',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cls[tone]}`}>
      {children}
    </span>
  );
}

export function SectionCard({
  title,
  description,
  right,
  children,
  className = '',
}: {
  title: string;
  description?: string;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`glass-panel p-5 ${className}`}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">{title}</h2>
          {description && <p className="mt-0.5 text-sm text-slate-500 dark:text-slate-400">{description}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-300">
      {message}
    </div>
  );
}
