import React, { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Save } from 'lucide-react';
import { apiFetch } from '../api/client';
import { ErrorBanner, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface SettingsData {
  scheduler_name: string;
  model_id: string;
  backend: string;
  num_blocks: number;
  ttft_slo: number;
  tpot_slo: number;
  available_schedulers: string[];
  available_models: string[];
}

export function SettingsPage() {
  const qc = useQueryClient();
  const { data } = useQuery<SettingsData>({
    queryKey: ['settings'],
    queryFn: () => apiFetch('/api/v1/settings'),
  });

  const [schedulerName, setSchedulerName] = useState('harp');
  const [modelId, setModelId] = useState('tiny-random');
  const [numBlocks, setNumBlocks] = useState(256);
  const [ttftSlo, setTtftSlo] = useState(2.0);
  const [tpotSlo, setTpotSlo] = useState(0.10);
  const [tokenBudget, setTokenBudget] = useState(512);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    if (data) {
      setSchedulerName(data.scheduler_name);
      setModelId(data.model_id);
      setNumBlocks(data.num_blocks);
      setTtftSlo(data.ttft_slo);
      setTpotSlo(data.tpot_slo);
    }
  }, [data]);

  const saveMut = useMutation({
    mutationFn: () =>
      apiFetch('/api/v1/settings', {
        method: 'POST',
        body: JSON.stringify({
          scheduler_name: schedulerName,
          model_id: modelId,
          num_blocks: numBlocks,
          ttft_slo: ttftSlo,
          tpot_slo: tpotSlo,
          token_budget: tokenBudget,
          note: 'Applied from Settings page',
        }),
      }),
    onSuccess: () => {
      setSavedMsg('Configuration validated and applied to live worker.');
      qc.invalidateQueries({ queryKey: ['settings'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
  });

  return (
    <div>
      <PageHeader
        title="Platform Settings"
        subtitle="Configure active scheduling policy, inference model adapter, KV-cache capacity, and SLO targets."
        badge={<StatusPill tone="sky">Backend: {data?.backend ?? '—'}</StatusPill>}
      />

      {saveMut.error && <div className="mb-4"><ErrorBanner message={(saveMut.error as Error).message} /></div>}
      {savedMsg && (
        <div className="mb-4 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-sm text-emerald-700 dark:text-emerald-300">
          {savedMsg}
        </div>
      )}

      <SectionCard title="Runtime Serving Worker Configuration" description="Validated server-side before reconfiguring the live serving engine.">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Scheduling Policy</label>
            <select
              value={schedulerName}
              onChange={(e) => setSchedulerName(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            >
              {(data?.available_schedulers ?? ['static', 'dynamic', 'continuous', 'chunked', 'adaptive', 'harp', 'rl']).map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Inference Model</label>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            >
              {(data?.available_models ?? ['tiny-random', 'distilgpt2', 'gpt2']).map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">KV-Cache Capacity (blocks × 16 tok)</label>
            <input
              type="number"
              min={16}
              max={32768}
              value={numBlocks}
              onChange={(e) => setNumBlocks(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">TTFT SLO (seconds)</label>
            <input
              type="number"
              step={0.1}
              min={0.1}
              value={ttftSlo}
              onChange={(e) => setTtftSlo(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">TPOT SLO (seconds)</label>
            <input
              type="number"
              step="any"
              min={0.005}
              value={tpotSlo}
              onChange={(e) => setTpotSlo(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Chunked Fixed Budget (if chunked)</label>
            <input
              type="number"
              min={16}
              value={tokenBudget}
              onChange={(e) => setTokenBudget(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
            />
          </div>
        </div>

        <div className="mt-5">
          <button
            onClick={() => saveMut.mutate()}
            disabled={saveMut.isPending}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
          >
            <Save className="h-4 w-4" />
            {saveMut.isPending ? 'Applying...' : 'Validate & Apply Configuration'}
          </button>
        </div>
      </SectionCard>
    </div>
  );
}
