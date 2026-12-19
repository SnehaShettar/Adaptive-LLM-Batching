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
    <div className="mb-6 flex flex-col gap-3 border-b border-slate-300/70 pb-4 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">{title}</h1>
          {badge}
        </div>
        <p className="mt-1.5 text-base text-slate-600">{subtitle}</p>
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
    slate: 'text-slate-900',
    teal: 'text-teal-700',
    sky: 'text-sky-700',
    amber: 'text-amber-700',
    rose: 'text-rose-700',
    indigo: 'text-indigo-700',
  };
  return (
    <div className="glass-panel flex flex-col justify-between p-5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-semibold uppercase tracking-wide text-slate-600">
          {label}
        </span>
        {icon && <span className="text-slate-500">{icon}</span>}
      </div>
      <div className={`mt-2.5 font-mono text-3xl font-bold ${accentRing[accent]}`}>{value}</div>
      {subtext && <div className="mt-1.5 text-sm text-slate-600">{subtext}</div>}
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
    emerald: 'bg-emerald-100/85 text-emerald-800 border-emerald-300',
    sky: 'bg-sky-100/85 text-sky-800 border-sky-300',
    amber: 'bg-amber-100/85 text-amber-900 border-amber-300',
    rose: 'bg-rose-100/85 text-rose-800 border-rose-300',
    indigo: 'bg-violet-100/85 text-violet-800 border-violet-300',
    slate: 'bg-slate-200/80 text-slate-800 border-slate-300',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-semibold ${cls[tone]}`}>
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
          <h2 className="text-lg font-bold text-slate-900">{title}</h2>
          {description && <p className="mt-1 text-sm text-slate-600">{description}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-rose-300 bg-rose-50/90 px-4 py-3 text-base text-rose-800">
      {message}
    </div>
  );
}
