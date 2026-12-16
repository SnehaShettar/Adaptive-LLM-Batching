import React from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch, SchedulingDecision, StatusSnapshot } from '../api/client';
import { MetricCard, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

export function AdaptiveBatchingPage() {
  const { data: status } = useQuery<StatusSnapshot>({
    queryKey: ['status'],
    queryFn: () => apiFetch<StatusSnapshot>('/api/v1/status'),
    refetchInterval: 900,
  });

  const { data: snap } = useQuery<{ decisions: SchedulingDecision[] }>({
    queryKey: ['scheduler-snapshot'],
    queryFn: () => apiFetch('/api/v1/scheduler/snapshot'),
    refetchInterval: 900,
  });

  const decs = snap?.decisions ?? [];
  const latest = decs.length ? decs[decs.length - 1] : status?.latest_decision;

  const chartData = decs.map((d) => ({
    iter: d.iteration,
    budget: d.selected_budget,
    knee: d.roofline_knee_tokens,
    prefill: d.prefill_tokens,
    decode: d.decode_tokens,
    compute_ms: Number((d.predicted_compute_s * 1000).toFixed(2)),
    memory_ms: Number((d.predicted_memory_s * 1000).toFixed(2)),
    pred_ms: Number((d.predicted_step_s * 1000).toFixed(2)),
    meas_ms: Number((d.measured_step_s * 1000).toFixed(2)),
  }));

  return (
    <div>
      <PageHeader
        title="Adaptive Batching & Token Budget Controller"
        subtitle="Inspect roofline-knee sizing, candidate budget scoring, compute vs memory balance, and SLO pressure."
        badge={<StatusPill tone="indigo">Mode: {latest?.controller_mode ?? status?.scheduler ?? '—'}</StatusPill>}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Current Token Budget" value={latest?.selected_budget ?? '—'} subtext={`Roofline knee: ${latest?.roofline_knee_tokens ?? 0} tok`} accent="teal" />
        <MetricCard label="Batch Composition" value={`${latest?.prefill_tokens ?? 0}P + ${latest?.decode_tokens ?? 0}D`} subtext={`${latest?.active_seqs ?? 0} active sequences`} accent="sky" />
        <MetricCard
          label="Compute vs Memory Time"
          value={`${((latest?.predicted_compute_s ?? 0) * 1000).toFixed(2)} / ${((latest?.predicted_memory_s ?? 0) * 1000).toFixed(2)} ms`}
          subtext={`Pred ${((latest?.predicted_step_s ?? 0) * 1000).toFixed(2)} ms · Meas ${((latest?.measured_step_s ?? 0) * 1000).toFixed(2)} ms`}
          accent="indigo"
        />
        <MetricCard label="SLO Pressure" value={`${((latest?.slo_pressure ?? 0) * 100).toFixed(1)}%`} subtext={`KV reserved: ${latest?.kv_reserved_blocks ?? 0} blocks`} accent="amber" />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Token Budget Adaptation Over Iterations" description="Chosen budget vs roofline knee and actual prefill/decode tokens.">
          <div className="h-72 w-full">
            {chartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">Run live prompts to observe dynamic token-budget adaptation.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="iter" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Line type="stepAfter" dataKey="budget" name="Selected Budget" stroke="#0d9488" strokeWidth={2.5} dot={false} />
                  <Line type="monotone" dataKey="knee" name="Roofline Knee" stroke="#6366f1" strokeDasharray="4 4" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="prefill" name="Prefill Tokens" stroke="#0284c7" strokeWidth={1.8} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        <SectionCard title="Roofline Compute vs Memory & Measured Latency" description="Per-iteration compute time, memory time, and actual wall-clock latency.">
          <div className="h-72 w-full">
            {chartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">No iterations recorded yet.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData.slice(-25)}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="iter" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} unit="ms" />
                  <Tooltip />
                  <Bar dataKey="compute_ms" name="Compute (ms)" fill="#0284c7" />
                  <Bar dataKey="memory_ms" name="Memory (ms)" fill="#f59e0b" />
                  <Bar dataKey="meas_ms" name="Measured (ms)" fill="#0d9488" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      </div>

      {latest?.candidates && latest.candidates.length > 0 && (
        <div className="mt-6">
          <SectionCard title={`Latest Candidate Budget Evaluation (Iteration #${latest.iteration})`} description={latest.explanation}>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-3">Budget</th>
                    <th className="py-2 pr-3">Prefill</th>
                    <th className="py-2 pr-3">Decode</th>
                    <th className="py-2 pr-3">Pred Step (ms)</th>
                    <th className="py-2 pr-3">TTFT Risk</th>
                    <th className="py-2 pr-3">TPOT Risk</th>
                    <th className="py-2 pr-3">KV Pressure</th>
                    <th className="py-2 pr-3">Obj Score (lower=better)</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                  {latest.candidates.map((c, idx) => (
                    <tr key={idx} className={c.budget === latest.selected_budget ? 'bg-teal-500/10' : ''}>
                      <td className="py-2 pr-3 font-mono font-semibold">{c.budget}</td>
                      <td className="py-2 pr-3 font-mono">{c.prefill_tokens}</td>
                      <td className="py-2 pr-3 font-mono">{c.decode_tokens}</td>
                      <td className="py-2 pr-3 font-mono">{(c.predicted_step_s * 1000).toFixed(2)}</td>
                      <td className="py-2 pr-3 font-mono">{c.ttft_risk.toFixed(3)}</td>
                      <td className="py-2 pr-3 font-mono">{c.tpot_risk.toFixed(3)}</td>
                      <td className="py-2 pr-3 font-mono">{c.kv_pressure.toFixed(3)}</td>
                      <td className="py-2 pr-3 font-mono font-semibold">{c.score.toFixed(4)}</td>
                      <td className="py-2">{c.budget === latest.selected_budget ? <StatusPill tone="emerald">SELECTED</StatusPill> : c.reason}</td>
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
