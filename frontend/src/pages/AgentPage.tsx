import React from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Bot, Check, RotateCcw, Search, X } from 'lucide-react';
import { apiFetch } from '../api/client';
import { MetricCard, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface Recommendation {
  id: string;
  created_at: string;
  category: string;
  severity: string;
  title: string;
  rationale: string;
  evidence: Record<string, unknown>;
  estimated_effect: string;
  confidence: string;
  status: string;
}

export function AgentPage() {
  const qc = useQueryClient();
  const { data } = useQuery<{
    summary: string;
    analysis_overhead_ms: number;
    prediction_errors: { completed_samples: number; output_len_mae: number | null; step_latency_mape: number | null };
    memory_pressure: { utilization: number; reserved_blocks: number; total_preemptions: number };
    recommendations: Recommendation[];
    config_history: Array<{ id: number; created_at: string; actor: string; note: string; config: Record<string, unknown> }>;
  }>({
    queryKey: ['agent-state'],
    queryFn: () => apiFetch('/api/v1/agent'),
  });

  const analyzeMut = useMutation({
    mutationFn: () => apiFetch('/api/v1/agent/analyze', { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['agent-state'] }),
  });

  const approveMut = useMutation({
    mutationFn: (id: string) => apiFetch(`/api/v1/agent/recommendations/${id}/approve`, { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['agent-state'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
  });

  const rejectMut = useMutation({
    mutationFn: (id: string) => apiFetch(`/api/v1/agent/recommendations/${id}/reject`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['agent-state'] }),
  });

  const rollbackMut = useMutation({
    mutationFn: () => apiFetch('/api/v1/agent/rollback', { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['agent-state'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
  });

  return (
    <div>
      <PageHeader
        title="Optimization Agent"
        subtitle="Out-of-loop statistical drift, anomaly, and memory-pressure advisor with explicit approval gates and rollback."
        actions={
          <div className="flex gap-2">
            <button
              onClick={() => analyzeMut.mutate()}
              disabled={analyzeMut.isPending}
              className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500"
            >
              <Search className="h-4 w-4" /> Run Analysis
            </button>
            <button
              onClick={() => rollbackMut.mutate()}
              disabled={rollbackMut.isPending}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-2 text-sm hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <RotateCcw className="h-4 w-4" /> Rollback Last Change
            </button>
          </div>
        }
      />

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard label="Agent Analysis Overhead" value={`${data?.analysis_overhead_ms ?? 0} ms`} subtext="Zero overhead in critical serving loop" icon={<Bot className="h-4 w-4" />} accent="teal" />
        <MetricCard label="Output Prediction MAE" value={data?.prediction_errors.output_len_mae ?? 'N/A'} subtext={`${data?.prediction_errors.completed_samples ?? 0} completed samples`} accent="sky" />
        <MetricCard
          label="Step Latency MAPE"
          value={data?.prediction_errors.step_latency_mape != null ? `${(data.prediction_errors.step_latency_mape * 100).toFixed(1)}%` : 'N/A'}
          subtext={`KV Util ${((data?.memory_pressure.utilization ?? 0) * 100).toFixed(1)}%`}
          accent="amber"
        />
      </div>

      <div className="mb-6 rounded-xl border border-slate-200/80 bg-white/60 p-4 text-sm dark:border-slate-800 dark:bg-slate-900/60">
        {data?.summary}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <SectionCard title="Recommendations & Approval Queue" description="No infrastructure or configuration changes apply without explicit human approval." className="lg:col-span-7">
          <div className="space-y-3">
            {(data?.recommendations ?? []).length === 0 ? (
              <p className="py-8 text-center text-sm text-slate-500">Click "Run Analysis" to inspect live telemetry and prediction drift.</p>
            ) : (
              (data?.recommendations ?? []).map((rec) => (
                <div key={rec.id} className="glass-subtle p-4 text-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <StatusPill tone={rec.severity === 'critical' ? 'rose' : rec.severity === 'warning' ? 'amber' : 'sky'}>{rec.severity}</StatusPill>
                      <span className="font-semibold">{rec.title}</span>
                    </div>
                    <StatusPill tone={rec.status === 'applied' ? 'emerald' : rec.status === 'rejected' ? 'rose' : 'slate'}>
                      {rec.status}
                    </StatusPill>
                  </div>
                  <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">{rec.rationale}</p>
                  <p className="mt-1 text-xs text-teal-600 dark:text-teal-400">Expected effect: {rec.estimated_effect} (confidence: {rec.confidence})</p>
                  {rec.status === 'pending' && (
                    <div className="mt-3 flex gap-2">
                      <button
                        onClick={() => approveMut.mutate(rec.id)}
                        className="inline-flex items-center gap-1 rounded bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-500"
                      >
                        <Check className="h-3.5 w-3.5" /> Approve & Apply
                      </button>
                      <button
                        onClick={() => rejectMut.mutate(rec.id)}
                        className="inline-flex items-center gap-1 rounded border border-slate-400 px-3 py-1 text-xs font-medium hover:bg-slate-200 dark:hover:bg-slate-700"
                      >
                        <X className="h-3.5 w-3.5" /> Reject
                      </button>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </SectionCard>

        <SectionCard title="Approved Change & Rollback Audit Log" description="Full history of applied configuration updates." className="lg:col-span-5">
          {(data?.config_history ?? []).length === 0 ? (
            <p className="py-8 text-center text-sm text-slate-500">No configuration changes recorded yet.</p>
          ) : (
            <div className="space-y-2.5 text-xs">
              {(data?.config_history ?? []).map((h) => (
                <div key={h.id} className="glass-subtle p-3">
                  <div className="flex items-center justify-between font-semibold">
                    <span>#{h.id} · {h.actor}</span>
                    <span className="font-mono text-slate-500">{h.created_at.slice(0, 19)}</span>
                  </div>
                  <p className="mt-1 text-slate-600 dark:text-slate-400">{h.note}</p>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">{JSON.stringify(h.config)}</div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
}
