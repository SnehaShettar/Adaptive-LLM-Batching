import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Download } from 'lucide-react';
import { apiFetch } from '../api/client';
import { PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface DatasetInfo {
  id: string;
  name: string;
  source: string;
  license: string;
  target_definition: string;
  provenance: string;
  num_samples?: number;
  columns?: string[];
  splits?: Record<string, number>;
  preview: Array<Record<string, string>>;
  distribution?: {
    column: string;
    min: number;
    median: number;
    p90: number;
    max: number;
    bins: Array<{ range: string; count: number }>;
  };
}

export function DatasetsPage() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const { data } = useQuery<{ version: string; datasets: DatasetInfo[] }>({
    queryKey: ['datasets'],
    queryFn: () => apiFetch('/api/v1/datasets'),
  });

  const datasets = data?.datasets ?? [];
  const active = datasets.find((d) => d.id === selectedId) ?? datasets[0];

  return (
    <div>
      <PageHeader
        title="Dataset Explorer"
        subtitle="Inspect versioned prompt-length, hardware-latency, and BurstGPT-style arrival trace datasets."
        badge={<StatusPill tone="sky">Manifest v{data?.version ?? '2.0.0'}</StatusPill>}
      />

      {datasets.length === 0 ? (
        <SectionCard title="No Datasets Found" description="Run the dataset preparation builder or inspect datasets/manifest.json.">
          <p className="text-sm text-slate-500">No dataset entries registered yet.</p>
        </SectionCard>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {datasets.map((ds) => (
              <button
                key={ds.id}
                onClick={() => setSelectedId(ds.id)}
                className={`glass-panel p-4 text-left transition ${
                  active?.id === ds.id ? 'ring-2 ring-teal-500' : 'hover:border-teal-500/50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm">{ds.name}</span>
                  <StatusPill tone="slate">{ds.num_samples ?? 0} rows</StatusPill>
                </div>
                <div className="mt-1 text-xs text-slate-500">{ds.source} · {ds.license}</div>
                <div className="mt-2 font-mono text-[11px] text-teal-600 dark:text-teal-400">
                  Target: {ds.target_definition}
                </div>
              </button>
            ))}
          </div>

          {active && (
            <>
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <SectionCard
                  title={`${active.name} — Metadata & Splits`}
                  description={active.provenance}
                  right={
                    <a
                      href={`/api/v1/datasets/${active.id}/export`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 px-3 py-1.5 text-xs font-medium text-teal-600 hover:bg-teal-500/10 dark:text-teal-400"
                    >
                      <Download className="h-3.5 w-3.5" /> Export CSV
                    </a>
                  }
                >
                  <dl className="grid grid-cols-2 gap-3 text-xs">
                    <div className="glass-subtle min-w-0 p-2.5"><dt className="text-slate-500">Source</dt><dd className="mt-0.5 break-words font-medium">{active.source}</dd></div>
                    <div className="glass-subtle min-w-0 p-2.5"><dt className="text-slate-500">License</dt><dd className="mt-0.5 break-words font-medium">{active.license}</dd></div>
                    <div className="glass-subtle min-w-0 p-2.5"><dt className="text-slate-500">Samples</dt><dd className="mt-0.5 font-mono font-medium">{active.num_samples ?? 0}</dd></div>
                    <div className="glass-subtle min-w-0 p-2.5">
                      <dt className="text-slate-500">Splits</dt>
                      <dd className="mt-1 flex flex-wrap gap-1 font-mono text-[11px]">
                        {active.splits
                          ? Object.entries(active.splits).map(([sp, cnt]) => (
                              <span key={sp} className="rounded bg-slate-200/70 px-1.5 py-0.5 dark:bg-slate-800">
                                {sp}:{cnt}
                              </span>
                            ))
                          : 'N/A'}
                      </dd>
                    </div>
                  </dl>
                  <div className="mt-3 text-xs text-slate-500">
                    Schema columns: <span className="font-mono">{(active.columns ?? []).join(', ')}</span>
                  </div>
                </SectionCard>

                <SectionCard
                  title={`Distribution (${active.distribution?.column ?? 'N/A'})`}
                  description={
                    active.distribution
                      ? `min=${active.distribution.min.toFixed(2)}, median=${active.distribution.median.toFixed(2)}, p90=${active.distribution.p90.toFixed(2)}, max=${active.distribution.max.toFixed(2)}`
                      : 'No numeric distribution available'
                  }
                >
                  <div className="h-52 w-full">
                    {active.distribution ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={active.distribution.bins}>
                          <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                          <XAxis dataKey="range" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Bar dataKey="count" fill="#0284c7" />
                        </BarChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="flex h-full items-center justify-center text-sm text-slate-500">No distribution chart</div>
                    )}
                  </div>
                </SectionCard>
              </div>

              <SectionCard title="Dataset Preview (Top 15 Rows)" description="Actual records read from disk.">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                        {(active.columns ?? []).slice(0, 8).map((c) => (
                          <th key={c} className="py-2 pr-3">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                      {active.preview.map((row, i) => (
                        <tr key={i}>
                          {(active.columns ?? []).slice(0, 8).map((c) => (
                            <td key={c} className="max-w-[200px] truncate py-2 pr-3 font-mono">{row[c]}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </SectionCard>
            </>
          )}
        </div>
      )}
    </div>
  );
}
