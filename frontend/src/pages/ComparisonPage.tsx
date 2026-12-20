import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiFetch } from '../api/client';
import { PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface DatasetEntry {
  archived_historical: boolean;
  source_file: string;
  execution_mode?: string;
  rows: Array<Record<string, string>>;
}

export function ComparisonPage() {
  const { data } = useQuery<{
    archived: Record<string, DatasetEntry>;
    v3?: Record<string, DatasetEntry>;
    v2: Record<string, DatasetEntry>;
  }>({
    queryKey: ['historical-benchmarks'],
    queryFn: () => apiFetch('/api/v1/benchmarks/historical'),
  });

  const [selectedKey, setSelectedKey] = useState<string>('RTX 30 req/s · CV 1 · 2048 blocks');

  const allEntries: Record<string, DatasetEntry> = {
    ...(data?.v3 ?? {}),
    ...(data?.archived ?? {}),
    ...(data?.v2 ?? {}),
  };
  const keys = Object.keys(allEntries);
  const activeKey = allEntries[selectedKey] ? selectedKey : keys[0];
  const active = activeKey ? allEntries[activeKey] : undefined;

  const chartRows = (active?.rows ?? []).slice(0, 25).map((r) => ({
    label: `${r.scheduler}${r.rate ? `@${r.rate}` : ''}${r.label && r.label !== r.scheduler ? ` (${r.label})` : ''}`,
    slo: Number(r.slo_attainment ?? 0) * 100,
    throughput: Number(r.throughput_tok_s ?? 0),
    ttft_p99_ms: Number(r.ttft_p99 ?? 0) * 1000,
  }));

  return (
    <div>
      <PageHeader
        title="Performance Comparison"
        subtitle="V3 shows three-seed means. Calibration-dependent results are exploratory. Earlier experiments use different protocols."
        badge={
          active && (
            <StatusPill tone={active.archived_historical ? 'amber' : 'emerald'}>
              {data?.v3?.[activeKey] ? 'V3 · THREE SEEDS' : active.archived_historical ? 'ARCHIVED HISTORICAL CSV' : 'NEWLY MEASURED V2 CSV'}
            </StatusPill>
          )
        }
      />

      <div className="mb-6 flex flex-wrap gap-2">
        {keys.map((k) => {
          const item = allEntries[k];
          return (
            <button
              key={k}
              onClick={() => setSelectedKey(k)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                activeKey === k
                  ? 'border-teal-500 bg-teal-500/20 text-teal-700 dark:text-teal-300'
                  : 'border-slate-300 text-slate-600 dark:border-slate-700 dark:text-slate-400'
              }`}
            >
              {k} {data?.v3?.[k] ? '(v3)' : item.archived_historical ? '(archived)' : '(v2)'}
            </button>
          );
        })}
      </div>

      {active && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <SectionCard title="SLO Attainment (%)" description={`Source: ${active.source_file}`}>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartRows}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                    <XAxis dataKey="label" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" height={60} />
                    <YAxis tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="slo" name="SLO Attainment (%)" fill="#0d9488" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>

            <SectionCard title="Throughput (tok/s)" description="Output tokens generated per second across runs.">
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartRows}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                    <XAxis dataKey="label" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" height={60} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="throughput" name="Throughput (tok/s)" fill="#0284c7" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>
          </div>

          <SectionCard title={`Metrics — ${active.source_file}`} description={data?.v3?.[activeKey] ? 'Mean of 3 runs per policy, including means of run-level percentiles.' : active.archived_historical ? 'Preserved unmodified historical CSV.' : 'Newly generated v2 experiment CSV.'}>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-3">Scheduler</th>
                    <th className="py-2 pr-3">Rate</th>
                    <th className="py-2 pr-3">Throughput</th>
                    <th className="py-2 pr-3">Goodput</th>
                    <th className="py-2 pr-3">SLO %</th>
                    <th className="py-2 pr-3">TTFT P99 (s)</th>
                    <th className="py-2 pr-3">TPOT P99 (s)</th>
                    <th className="py-2 pr-3">ITL P99 (s)</th>
                    <th className="py-2">Preempts</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                  {active.rows.map((r, i) => (
                    <tr key={i}>
                      <td className="py-2 pr-3 font-mono font-semibold">{r.label || r.scheduler}</td>
                      <td className="py-2 pr-3 font-mono">{r.rate ?? '—'}</td>
                      <td className="py-2 pr-3 font-mono">{Number(r.throughput_tok_s).toFixed(2)}</td>
                      <td className="py-2 pr-3 font-mono">{Number(r.goodput_req_s).toFixed(3)}</td>
                      <td className="py-2 pr-3 font-mono">{(Number(r.slo_attainment) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-3 font-mono">{Number(r.ttft_p99).toFixed(4)}</td>
                      <td className="py-2 pr-3 font-mono">{Number(r.tpot_p99).toFixed(4)}</td>
                      <td className="py-2 pr-3 font-mono">{Number(r.itl_p99).toFixed(4)}</td>
                      <td className="py-2 font-mono">{r.preemptions}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </div>
      )}
    </div>
  );
}
