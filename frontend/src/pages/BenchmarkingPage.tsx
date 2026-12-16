import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play } from 'lucide-react';
import { apiFetch } from '../api/client';
import { ErrorBanner, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

const ALL_POLICIES = ['static', 'dynamic', 'continuous', 'chunked', 'adaptive', 'harp', 'rl'];

export function BenchmarkingPage() {
  const qc = useQueryClient();
  const [name, setName] = useState('HARP-Batch vs Baselines');
  const [mode, setMode] = useState<'discrete_event_simulation' | 'measured_trace_replay'>('discrete_event_simulation');
  const [selectedPolicies, setSelectedPolicies] = useState<string[]>(['continuous', 'chunked', 'adaptive', 'harp']);
  const [rate, setRate] = useState(4.5);
  const [numRequests, setNumRequests] = useState(120);
  const [burstiness, setBurstiness] = useState(1.0);
  const [seed, setSeed] = useState(0);
  const [numBlocks, setNumBlocks] = useState(2048);
  const [hardware, setHardware] = useState('A100-40GB');
  const [infModel, setInfModel] = useState('Llama-2-7B');
  const [ttftSlo, setTtftSlo] = useState(2.0);
  const [tpotSlo, setTpotSlo] = useState(0.10);

  const { data: jobsData } = useQuery<{ jobs: Array<Record<string, unknown>> }>({
    queryKey: ['benchmark-jobs'],
    queryFn: () => apiFetch('/api/v1/benchmarks/jobs'),
    refetchInterval: 1500,
  });

  const runMut = useMutation({
    mutationFn: () =>
      apiFetch('/api/v1/benchmarks/run', {
        method: 'POST',
        body: JSON.stringify({
          name,
          execution_mode: mode,
          schedulers: selectedPolicies,
          rate,
          num_requests: numRequests,
          burstiness,
          seed,
          num_blocks: numBlocks,
          hardware,
          inference_model: infModel,
          ttft_slo: ttftSlo,
          tpot_slo: tpotSlo,
        }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['benchmark-jobs'] }),
  });

  function togglePolicy(p: string) {
    setSelectedPolicies((prev) =>
      prev.includes(p) ? (prev.length > 1 ? prev.filter((x) => x !== p) : prev) : [...prev, p]
    );
  }

  return (
    <div>
      <PageHeader
        title="Controlled Benchmarking"
        subtitle="Execute simulation sweeps or measured PyTorch trace replays across original and HARP-Batch policies."
        badge={<StatusPill tone={mode === 'measured_trace_replay' ? 'sky' : 'amber'}>{mode}</StatusPill>}
      />

      {runMut.error && <div className="mb-4"><ErrorBanner message={(runMut.error as Error).message} /></div>}

      <SectionCard title="Experiment Configuration" description="Identical seeds, workloads, and SLO thresholds are shared across every selected policy." className="mb-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Execution Mode</label>
            <select
              value={mode}
              onChange={(e) => {
                const m = e.target.value as typeof mode;
                setMode(m);
                if (m === 'measured_trace_replay') {
                  setInfModel('tiny-random');
                  setNumRequests(24);
                  setNumBlocks(256);
                } else {
                  setInfModel('Llama-2-7B');
                  setNumRequests(120);
                  setNumBlocks(2048);
                }
              }}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="discrete_event_simulation">Discrete-Event Simulation</option>
              <option value="measured_trace_replay">Measured Trace Replay (PyTorch)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Hardware / Model</label>
            <div className="flex gap-2">
              <select value={hardware} onChange={(e) => setHardware(e.target.value)} className="w-1/2 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-xs dark:border-slate-700 dark:bg-slate-900">
                <option value="A100-40GB">A100-40GB</option>
                <option value="L4-24GB">L4-24GB</option>
              </select>
              <select value={infModel} onChange={(e) => setInfModel(e.target.value)} className="w-1/2 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-xs dark:border-slate-700 dark:bg-slate-900">
                <option value="Llama-2-7B">Llama-2-7B</option>
                <option value="TinyLlama-1.1B">TinyLlama-1.1B</option>
                <option value="tiny-random">tiny-random</option>
                <option value="gpt2">gpt2</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Arrival Rate (req/s) & Burst CV</label>
            <div className="flex gap-2">
              <input type="number" step={0.5} value={rate} onChange={(e) => setRate(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-900" />
              <input type="number" step={0.5} value={burstiness} onChange={(e) => setBurstiness(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-900" />
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Requests / Seed / KV Blocks</label>
            <div className="flex gap-2">
              <input type="number" value={numRequests} onChange={(e) => setNumRequests(Number(e.target.value))} className="w-1/3 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-900" />
              <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="w-1/3 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-900" />
              <input type="number" value={numBlocks} onChange={(e) => setNumBlocks(Number(e.target.value))} className="w-1/3 rounded-lg border border-slate-300 bg-white/80 px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-900" />
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {ALL_POLICIES.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => togglePolicy(p)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  selectedPolicies.includes(p)
                    ? 'border-teal-500 bg-teal-500/20 text-teal-700 dark:text-teal-300'
                    : 'border-slate-300 text-slate-500 dark:border-slate-700'
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          <button
            onClick={() => runMut.mutate()}
            disabled={runMut.isPending}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" /> Run Controlled Experiment
          </button>
        </div>
      </SectionCard>

      <div className="space-y-4">
        {(jobsData?.jobs ?? []).map((job) => {
          const rows = (job.rows as Array<Record<string, unknown>>) ?? [];
          return (
            <SectionCard
              key={String(job.id)}
              title={`Experiment ${String(job.id)}`}
              description={`Mode: ${String(job.execution_mode)} · Status: ${String(job.status)} (${Math.round(Number(job.progress ?? 1) * 100)}%)`}
              right={<StatusPill tone={job.status === 'completed' ? 'emerald' : job.status === 'failed' ? 'rose' : 'sky'}>{String(job.status)}</StatusPill>}
            >
              {Boolean(job.error) && <ErrorBanner message={String(job.error)} />}
              {rows.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                        <th className="py-2 pr-3">Scheduler</th>
                        <th className="py-2 pr-3">Throughput (tok/s)</th>
                        <th className="py-2 pr-3">Goodput (req/s)</th>
                        <th className="py-2 pr-3">SLO (%)</th>
                        <th className="py-2 pr-3">P99 TTFT (s)</th>
                        <th className="py-2 pr-3">P99 TPOT (ms)</th>
                        <th className="py-2 pr-3">P99 ITL (ms)</th>
                        <th className="py-2">Preemptions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                      {rows.map((r, i) => (
                        <tr key={i}>
                          <td className="py-2 pr-3 font-mono font-semibold">{String(r.scheduler)}</td>
                          <td className="py-2 pr-3 font-mono">{Number(r.throughput_tok_s).toFixed(1)}</td>
                          <td className="py-2 pr-3 font-mono">{Number(r.goodput_req_s).toFixed(3)}</td>
                          <td className="py-2 pr-3 font-mono font-semibold">{(Number(r.slo_attainment) * 100).toFixed(1)}%</td>
                          <td className="py-2 pr-3 font-mono">{Number(r.ttft_p99).toFixed(3)}</td>
                          <td className="py-2 pr-3 font-mono">{(Number(r.tpot_p99) * 1000).toFixed(2)}</td>
                          <td className="py-2 pr-3 font-mono">{(Number(r.itl_p99) * 1000).toFixed(2)}</td>
                          <td className="py-2 font-mono">{String(r.preemptions)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </SectionCard>
          );
        })}
      </div>
    </div>
  );
}
