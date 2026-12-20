import React from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, CheckCircle2, Cpu, Gauge, Layers, Zap } from 'lucide-react';
import { apiFetch, StatusSnapshot } from '../api/client';
import { ErrorBanner, MetricCard, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

export function OverviewPage() {
  const { data: status, error: stErr } = useQuery<StatusSnapshot>({
    queryKey: ['status'],
    queryFn: () => apiFetch<StatusSnapshot>('/api/v1/status'),
    refetchInterval: 1000,
  });

  const { data: ts } = useQuery<{ points: Array<Record<string, number>> }>({
    queryKey: ['timeseries'],
    queryFn: () => apiFetch('/api/v1/telemetry/timeseries?limit=120'),
    refetchInterval: 1500,
  });

  const { data: logs } = useQuery<{ events: Array<Record<string, unknown>> }>({
    queryKey: ['recent-logs'],
    queryFn: () => apiFetch('/api/v1/logs?limit=15'),
    refetchInterval: 1500,
  });

  const points = ts?.points ?? [];

  return (
    <div>
      <PageHeader
        title="Platform Overview"
        subtitle="Real-time serving metrics, iteration-level scheduler telemetry, and hardware health."
        badge={
          <StatusPill tone={status?.running ? 'emerald' : 'rose'}>
            {status?.running ? 'Worker Healthy' : 'Worker Stopped'}
          </StatusPill>
        }
      />

      <a href="/gpu-results" className="mb-5 block rounded-xl bg-slate-900 p-4 text-white">
        Explore recorded GPU results · RTX 4500 Ada · 126 scheduler runs and 36 Qwen trials →
      </a>
      {stErr && <ErrorBanner message={(stErr as Error).message} />}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Active / Waiting / Done"
          value={`${status?.active_requests ?? 0} / ${status?.waiting_requests ?? 0} / ${status?.completed_requests ?? 0}`}
          subtext={`Iteration #${status?.iteration ?? 0} · ${status?.total_generated_tokens ?? 0} tokens generated`}
          accent="sky"
          icon={<Layers className="h-4 w-4" />}
        />
        <MetricCard
          label="Output Throughput"
          value={`${status?.output_tokens_per_s ?? 0} tok/s`}
          subtext={`${status?.requests_per_s ?? 0} req/s · Goodput ${status?.slo_goodput_req_s ?? 0} req/s`}
          accent="teal"
          icon={<Zap className="h-4 w-4" />}
        />
        <MetricCard
          label="SLO Goodput & Attainment"
          value={`${((status?.slo_attainment ?? 1) * 100).toFixed(1)}%`}
          subtext={`Targets: TTFT <= ${status?.ttft_slo ?? 2}s, TPOT <= ${(status?.tpot_slo ?? 0.1) * 1000}ms`}
          accent="indigo"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <MetricCard
          label="KV-Cache Utilization"
          value={`${((status?.kv_utilization ?? 0) * 100).toFixed(1)}%`}
          subtext={`${status?.kv_used_blocks ?? 0}/${status?.kv_total_blocks ?? 0} blocks · ${status?.total_preemptions ?? 0} preemptions`}
          accent="amber"
          icon={<Cpu className="h-4 w-4" />}
        />
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard
          label="P99 TTFT"
          value={`${status?.ttft_p99_ms ?? 0} ms`}
          subtext="Time to first token (99th percentile)"
        />
        <MetricCard
          label="P99 TPOT"
          value={`${status?.tpot_p99_ms ?? 0} ms`}
          subtext="Mean time per output token (P99)"
        />
        <MetricCard
          label="P99 Inter-Token Latency"
          value={`${status?.itl_p99_ms ?? 0} ms`}
          subtext="Consecutive decode token gap (P99)"
        />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Predicted vs Measured Step Latency (ms)"
          description="Live iteration duration tracked by the scheduling worker."
          right={<Activity className="h-4 w-4 text-teal-500" />}
        >
          <div className="h-64 w-full">
            {points.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                Submit prompts in Live Inference Playground to stream step latency data.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={points}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="iteration" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} unit="ms" />
                  <Tooltip />
                  <Line type="monotone" dataKey="measured_ms" name="Measured (ms)" stroke="#0d9488" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="predicted_ms" name="Predicted (ms)" stroke="#0284c7" strokeDasharray="4 4" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        <SectionCard
          title="Dynamic Token Budget & KV Pressure"
          description="Per-step token budget and KV block occupancy over iterations."
          right={<Gauge className="h-4 w-4 text-sky-500" />}
        >
          <div className="h-64 w-full">
            {points.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                No scheduling iterations recorded yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={points}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="iteration" tick={{ fontSize: 12 }} />
                  <YAxis yAxisId="left" tick={{ fontSize: 12 }} />
                  <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 12 }} unit="%" />
                  <Tooltip />
                  <Area yAxisId="left" type="monotone" dataKey="budget" name="Token Budget" stroke="#6366f1" fill="#6366f1" fillOpacity={0.18} />
                  <Area yAxisId="right" type="monotone" dataKey="kv_util" name="KV Util (%)" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.15} />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      </div>

      <div className="mt-6">
        <SectionCard
          title="Recent Scheduling & Lifecycle Events"
          description={`Active policy: ${status?.scheduler ?? '—'} · Model: ${status?.model_id ?? '—'} · Predictor: ${status?.predictor ?? '—'}`}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-300/80 text-sm uppercase text-slate-600">
                  <th className="py-2.5 pr-4">ID</th>
                  <th className="py-2.5 pr-4">Service</th>
                  <th className="py-2.5 pr-4">Event</th>
                  <th className="py-2.5 pr-4">Req / Iter</th>
                  <th className="py-2.5">Message</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70">
                {(logs?.events ?? []).slice().reverse().map((ev) => (
                  <tr key={String(ev.event_id)} className="hover:bg-white/60">
                    <td className="py-2.5 pr-4 font-mono text-sm text-slate-600">#{String(ev.event_id)}</td>
                    <td className="py-2.5 pr-4 text-sm font-semibold">{String(ev.service)}</td>
                    <td className="py-2.5 pr-4 font-mono text-sm font-semibold text-teal-700">{String(ev.event_type)}</td>
                    <td className="py-2.5 pr-4 font-mono text-sm text-slate-600">
                      {ev.req_id != null ? `req ${String(ev.req_id)}` : ev.iteration != null ? `iter ${String(ev.iteration)}` : '—'}
                    </td>
                    <td className="py-2.5 text-sm text-slate-800">{String(ev.message)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
