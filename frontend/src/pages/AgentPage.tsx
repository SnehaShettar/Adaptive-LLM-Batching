import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Activity, Bot, ChartNoAxesCombined, Check, Clock3, RotateCcw, Search, ShieldCheck, X } from 'lucide-react';
import { apiFetch } from '../api/client';
import { OperationError, SectionHeading } from '../components/Operations';
import { WorkspaceHeader } from '../components/Workspace';
import './agent.css';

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
  const { data, error, isPending } = useQuery<{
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

  const [notice, setNotice] = useState('');
  const [failure, setFailure] = useState<Error | null>(null);
  const feedback = {
    onMutate: () => { setNotice(''); setFailure(null); },
    onError: (err: Error) => setFailure(err),
  };

  function refreshConfiguration() {
    return Promise.all([
      qc.invalidateQueries({ queryKey: ['agent-state'] }),
      qc.invalidateQueries({ queryKey: ['status'] }),
    ]);
  }

  const analyzeMut = useMutation({
    ...feedback,
    mutationFn: () => apiFetch('/api/v1/agent/analyze', { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['agent-state'] }),
  });

  const approveMut = useMutation({
    ...feedback,
    mutationFn: (id: string) => apiFetch<{ applied: boolean; approved_advisory?: boolean }>(
      `/api/v1/agent/recommendations/${id}/approve`, { method: 'POST' }),
    onSuccess: result => {
      if (result.applied) setNotice('Configuration change applied.');
      else if (result.approved_advisory) setNotice('Advisory approved. Configuration unchanged.');
      return refreshConfiguration();
    },
  });

  const rejectMut = useMutation({
    ...feedback,
    mutationFn: (id: string) => apiFetch(`/api/v1/agent/recommendations/${id}/reject`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['agent-state'] }),
  });

  const rollbackMut = useMutation({
    ...feedback,
    mutationFn: () => apiFetch<{ rolled_back: boolean }>('/api/v1/agent/rollback', { method: 'POST' }),
    onSuccess: result => {
      if (result.rolled_back) setNotice('Last configuration change rolled back.');
      return refreshConfiguration();
    },
  });

  const busy = analyzeMut.isPending || rollbackMut.isPending || approveMut.isPending || rejectMut.isPending;
  const errors = data?.prediction_errors;
  return <div className="atlas-stack agent-page">
    <WorkspaceHeader title="Optimization Agent"
      subtitle="Out-of-loop statistical drift, anomaly, and memory-pressure advisor with explicit approval gates and rollback."
      actions={<div className="ops-actions">
        <button className="ops-button primary" onClick={() => analyzeMut.mutate()} disabled={busy}>
          <Search size={16} /> Run Analysis
        </button>
        <button className="ops-button" onClick={() => rollbackMut.mutate()} disabled={busy}>
          <RotateCcw size={16} /> Rollback Last Change
        </button>
      </div>} />
    <OperationError error={error} />
    <OperationError error={failure} />
    {notice && <p className="agent-notice" role="status">{notice}</p>}
    {isPending && <p role="status">Loading agent state…</p>}
    {data && <>
      <div className="workspace-kpis">
        <section className="atlas-card workspace-metric">
          <h2>Agent Analysis Overhead <Bot size={19} /></h2>
          <div className="workspace-value">{data.analysis_overhead_ms ?? 0}<small>ms</small></div>
          <p>Zero overhead in critical serving loop. Analysis is timed separately.</p>
        </section>
        <section className="atlas-card workspace-metric">
          <h2>Output Prediction MAE <ChartNoAxesCombined size={18} /></h2>
          <div className="workspace-value">{errors?.output_len_mae ?? 'N/A'}</div>
          <p>{errors?.completed_samples ?? 0} completed samples</p>
        </section>
        <section className="atlas-card workspace-metric">
          <h2>Step Latency MAPE <Clock3 size={18} /></h2>
          <div className="workspace-value">
            {errors?.step_latency_mape == null ? 'N/A' : `${(errors.step_latency_mape * 100).toFixed(1)}%`}
          </div>
          <p>KV Util {((data.memory_pressure?.utilization ?? 0) * 100).toFixed(1)}%</p>
        </section>
      </div>
      <div className="atlas-card agent-summary" role="status" aria-busy={analyzeMut.isPending}>
        <Activity size={22} />{analyzeMut.isPending ? 'Analyzing telemetry…' : data.summary}
      </div>
      <aside className="agent-protection">
        <strong><ShieldCheck size={18} />HUMAN-IN-THE-LOOP PROTECTION</strong>
        Analysis is advisory. Configuration updates require explicit approval.
      </aside>
      <div className="agent-panels">
        <section className="atlas-card ops-card atlas-stack">
          <SectionHeading title="Recommendations & Approval Queue"
            description="No infrastructure or configuration changes apply without explicit human approval." />
          {!data.recommendations.length && <p className="ops-empty">Click "Run Analysis" to inspect live telemetry and prediction drift.</p>}
          {data.recommendations.map(rec => <article className="recommendation" key={rec.id} data-status={rec.status}>
            <header className="ops-row">
              <span className="ops-tag" data-tone={rec.severity}>{rec.severity}</span>
              <span className="ops-tag" data-tone={rec.status}>{rec.status}{rec.status === 'approved' && ' · advisory'}</span>
            </header>
            <h3>{rec.title}</h3>
            <p>{rec.rationale}</p>
            <dl>
              <dt>Estimated effect</dt><dd>{rec.estimated_effect}</dd>
              <dt>Confidence</dt><dd>{rec.confidence}</dd>
            </dl>
            <details>
              <summary>Evidence · {rec.id}</summary>
              <pre className="ops-json">{JSON.stringify(rec.evidence, null, 2)}</pre>
            </details>
            {rec.status === 'pending' && <div className="ops-actions">
              <button className="ops-button primary" disabled={busy} onClick={() => approveMut.mutate(rec.id)}>
                <Check size={16} />{approveMut.isPending && approveMut.variables === rec.id ? 'Approving…' : 'Approve & Apply'}
              </button>
              <button className="ops-button" disabled={busy} onClick={() => rejectMut.mutate(rec.id)}>
                <X size={16} />{rejectMut.isPending && rejectMut.variables === rec.id ? 'Rejecting…' : 'Reject'}
              </button>
            </div>}
          </article>)}
        </section>
        <section className="atlas-card ops-card agent-audit">
          <SectionHeading title="Approved Change & Rollback Audit Log" description="Full history of applied configuration updates." />
          {!data.config_history.length && <p className="ops-empty">No configuration changes recorded yet.</p>}
          {data.config_history.map(h => <article key={h.id}>
            <div className="ops-row"><strong>#{h.id} · {h.actor}</strong>
              <time dateTime={h.created_at}>{h.created_at.slice(0, 19)}</time>
            </div>
            <p>{h.note}</p>
            <pre className="ops-json">{JSON.stringify(h.config)}</pre>
          </article>)}
        </section>
      </div>
    </>}
  </div>;
}
