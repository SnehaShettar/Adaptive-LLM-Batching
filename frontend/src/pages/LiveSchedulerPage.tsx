import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiFetch, SchedulingDecision } from '../api/client';
import { PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface QueueItem {
  req_id: number;
  task: string;
  state: string;
  priority: number;
  prompt_len: number;
  num_computed: number;
  num_generated: number;
  pending: number;
  predicted_output_len: number | null;
  predicted_q10: number | null;
  predicted_q90: number | null;
  wait_time_s: number;
  aging_boost: number;
  remaining_work_est: number;
  blocks_held: number;
  prompt_preview: string;
}

export function LiveSchedulerPage() {
  const { data } = useQuery<{
    iteration: number;
    scheduler: string;
    waiting: QueueItem[];
    running: QueueItem[];
    decisions: SchedulingDecision[];
  }>({
    queryKey: ['scheduler-snapshot'],
    queryFn: () => apiFetch('/api/v1/scheduler/snapshot'),
    refetchInterval: 800,
  });

  const decisions = (data?.decisions ?? []).slice().reverse();

  return (
    <div>
      <PageHeader
        title="Live Scheduler"
        subtitle="Inspect waiting & running queues, prediction intervals, aging boosts, and per-iteration batch explanations."
        badge={<StatusPill tone="sky">Policy: {data?.scheduler ?? '—'} · Iter #{data?.iteration ?? 0}</StatusPill>}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title={`Waiting Queue (${data?.waiting.length ?? 0})`} description="Requests queued for prefill or re-admission after preemption.">
          {!data?.waiting.length ? (
            <p className="py-6 text-center text-sm text-slate-500">Waiting queue is empty.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-3">ID</th>
                    <th className="py-2 pr-3">Task</th>
                    <th className="py-2 pr-3">Prompt</th>
                    <th className="py-2 pr-3">Pred [q10–q90]</th>
                    <th className="py-2 pr-3">Wait / Age</th>
                    <th className="py-2">Rem Est</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                  {data.waiting.map((r) => (
                    <tr key={r.req_id}>
                      <td className="py-2 pr-3 font-mono font-semibold">#{r.req_id}</td>
                      <td className="py-2 pr-3">{r.task}</td>
                      <td className="py-2 pr-3 font-mono">{r.prompt_len}</td>
                      <td className="py-2 pr-3 font-mono">{r.predicted_output_len?.toFixed(0) ?? '—'} [{r.predicted_q10?.toFixed(0)}–{r.predicted_q90?.toFixed(0)}]</td>
                      <td className="py-2 pr-3 font-mono">{r.wait_time_s}s (+{r.aging_boost})</td>
                      <td className="py-2 font-mono">{r.remaining_work_est}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </SectionCard>

        <SectionCard title={`Running Batch (${data?.running.length ?? 0})`} description="Active sequences holding KV-cache blocks and generating tokens.">
          {!data?.running.length ? (
            <p className="py-6 text-center text-sm text-slate-500">No active running sequences right now.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-3">ID</th>
                    <th className="py-2 pr-3">Computed / Pending</th>
                    <th className="py-2 pr-3">Generated</th>
                    <th className="py-2 pr-3">Blocks</th>
                    <th className="py-2">Rem Est</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                  {data.running.map((r) => (
                    <tr key={r.req_id}>
                      <td className="py-2 pr-3 font-mono font-semibold">#{r.req_id}</td>
                      <td className="py-2 pr-3 font-mono">{r.num_computed} / {r.pending}</td>
                      <td className="py-2 pr-3 font-mono">{r.num_generated}</td>
                      <td className="py-2 pr-3 font-mono">{r.blocks_held}</td>
                      <td className="py-2 font-mono">{r.remaining_work_est}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </SectionCard>
      </div>

      <div className="mt-6">
        <SectionCard title="Iteration-by-Iteration Scheduling Explanations" description="Selected requests, rejected candidates, and controller rationale for every step.">
          <div className="space-y-3">
            {decisions.length === 0 ? (
              <p className="py-8 text-center text-sm text-slate-500">Submit requests to inspect live scheduling iterations.</p>
            ) : (
              decisions.slice(0, 20).map((d) => (
                <div key={d.iteration} className="glass-subtle p-3.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-teal-600 dark:text-teal-400">Iter #{d.iteration}</span>
                      <StatusPill tone="indigo">{d.controller_mode}</StatusPill>
                      <span className="font-mono">budget={d.selected_budget} (prefill={d.prefill_tokens}, decode={d.decode_tokens})</span>
                    </div>
                    <span className="font-mono text-slate-500">
                      selected=[{d.selected_req_ids.join(', ')}] · waiting_left=[{d.rejected_req_ids.join(', ')}] · meas={(d.measured_step_s * 1000).toFixed(2)}ms
                    </span>
                  </div>
                  <p className="mt-1.5 text-slate-700 dark:text-slate-300">{d.explanation}</p>
                </div>
              ))
            )}
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
