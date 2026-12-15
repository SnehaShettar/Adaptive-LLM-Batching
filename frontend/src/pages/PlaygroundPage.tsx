import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play, Send, Sparkles, Square, Zap } from 'lucide-react';
import { apiFetch, StatusSnapshot } from '../api/client';
import { ErrorBanner, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface ReqSummary {
  req_id: number;
  correlation_id: string;
  task: string;
  priority: number;
  state: string;
  prompt_text: string;
  prompt_len: number;
  max_output_tokens: number;
  num_computed: number;
  num_generated: number;
  generated_text: string;
  predicted_output_len: number | null;
  predicted_q10: number | null;
  predicted_q50: number | null;
  predicted_q90: number | null;
  num_preemptions: number;
  ttft_s: number | null;
  tpot_s: number | null;
  e2e_s: number | null;
  stop_reason: string | null;
}

const PRESET_CONCURRENT_PROMPTS = [
  { task: 'chat', max_output_tokens: 32, priority: 1, prompt_text: 'Large language model inference is memory-bandwidth bound during decoding because' },
  { task: 'code', max_output_tokens: 36, priority: 0, prompt_text: 'def binary_search(arr, target): lo, hi = 0, len(arr) - 1; mid =' },
  { task: 'summarize', max_output_tokens: 28, priority: 2, prompt_text: 'In summary, chunked prefill batching improves tail latency by' },
  { task: 'chat', max_output_tokens: 32, priority: -1, prompt_text: 'The roofline compute-to-memory knee in GPU scheduling occurs when' },
];

export function PlaygroundPage() {
  const qc = useQueryClient();
  const [promptText, setPromptText] = useState(
    'Adaptive token budgeting balances time-to-first-token and time-per-output-token by'
  );
  const [task, setTask] = useState<'chat' | 'summarize' | 'code' | 'reasoning'>('chat');
  const [maxTokens, setMaxTokens] = useState(32);
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(1.0);
  const [priority, setPriority] = useState(0);
  const [ttftSlo, setTtftSlo] = useState(2.0);
  const [tpotSlo, setTpotSlo] = useState(0.10);
  const [streamingText, setStreamingText] = useState('');
  const [streamingReqId, setStreamingReqId] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { data: status } = useQuery<StatusSnapshot>({
    queryKey: ['status'],
    queryFn: () => apiFetch<StatusSnapshot>('/api/v1/status'),
    refetchInterval: 1500,
  });

  const { data: supported } = useQuery<{ models: Array<{ model_id: string; approx_params: string; notes: string }> }>({
    queryKey: ['supported-models'],
    queryFn: () => apiFetch('/api/v1/models/supported'),
  });

  const { data: reqList } = useQuery<{ requests: ReqSummary[] }>({
    queryKey: ['live-requests'],
    queryFn: () => apiFetch('/api/v1/inference/requests?limit=25'),
    refetchInterval: 600,
  });

  const switchModelMut = useMutation({
    mutationFn: (model_id: string) =>
      apiFetch('/api/v1/settings', {
        method: 'POST',
        body: JSON.stringify({ model_id, note: 'Switched model from Playground' }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['status'] }),
    onError: (e: Error) => setErr(e.message),
  });

  const batchMut = useMutation({
    mutationFn: () =>
      apiFetch('/api/v1/inference/batch', {
        method: 'POST',
        body: JSON.stringify({
          requests: PRESET_CONCURRENT_PROMPTS.map((p) => ({
            ...p,
            temperature,
            top_p: topP,
            greedy: temperature === 0,
            ttft_slo: ttftSlo,
            tpot_slo: tpotSlo,
          })),
        }),
      }),
    onSuccess: () => {
      setErr(null);
      qc.invalidateQueries({ queryKey: ['live-requests'] });
    },
    onError: (e: Error) => setErr(e.message),
  });

  const cancelMut = useMutation({
    mutationFn: (reqId: number) =>
      apiFetch(`/api/v1/inference/cancel/${reqId}`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['live-requests'] }),
  });

  async function handleStreamSubmit(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setStreamingText('');
    setStreamingReqId(null);
    try {
      const res = await fetch('/api/v1/inference/submit/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt_text: promptText,
          task,
          max_output_tokens: maxTokens,
          temperature,
          top_p: topP,
          greedy: temperature === 0,
          priority,
          ttft_slo: ttftSlo,
          tpot_slo: tpotSlo,
        }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(j.detail || 'Submission failed');
      }
      const reader = res.body?.getReader();
      if (!reader) return;
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split('\n\n');
        buf = parts.pop() || '';
        for (const chunk of parts) {
          if (!chunk.startsWith('data: ')) continue;
          const payload = JSON.parse(chunk.slice(6));
          if (payload.type === 'queued' && payload.request?.req_id) {
            setStreamingReqId(payload.request.req_id);
          } else if (payload.type === 'token') {
            setStreamingText(payload.full_text ?? '');
          }
          qc.invalidateQueries({ queryKey: ['live-requests'] });
        }
      }
    } catch (e) {
      setErr((e as Error).message);
    }
  }

  return (
    <div>
      <PageHeader
        title="Live Inference Playground"
        subtitle="Submit real prompts for wall-clock scheduled prefill/decode execution and token streaming."
        badge={<StatusPill tone="sky">{status?.backend ?? 'loading'}</StatusPill>}
      />

      {err && <div className="mb-4"><ErrorBanner message={err} /></div>}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <SectionCard
          title="Prompt & Scheduling Configuration"
          description="Requests enter the live queue, get length-predicted, and join actual scheduled batches."
          className="lg:col-span-5"
        >
          <form onSubmit={handleStreamSubmit} className="space-y-4">
            <div>
              <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Inference Model</label>
              <select
                value={status?.model_id ?? 'tiny-random'}
                onChange={(e) => switchModelMut.mutate(e.target.value)}
                disabled={switchModelMut.isPending}
                className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
              >
                {(supported?.models ?? []).map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.model_id} ({m.approx_params})
                  </option>
                ))}
              </select>
              {switchModelMut.isPending && (
                <p className="mt-1 text-xs text-amber-500">Loading model weights & tokenizer...</p>
              )}
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Prompt</label>
              <textarea
                rows={4}
                value={promptText}
                onChange={(e) => setPromptText(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white/80 p-3 text-sm dark:border-slate-700 dark:bg-slate-900"
                placeholder="Enter a prompt..."
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Task Type</label>
                <select
                  value={task}
                  onChange={(e) => setTask(e.target.value as typeof task)}
                  className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
                >
                  <option value="chat">chat</option>
                  <option value="summarize">summarize</option>
                  <option value="code">code</option>
                  <option value="reasoning">reasoning</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Max Output Tokens</label>
                <input
                  type="number"
                  min={1}
                  max={512}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Temperature (0=greedy)</label>
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  max={2}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">Priority (-10..10)</label>
                <input
                  type="number"
                  min={-10}
                  max={10}
                  value={priority}
                  onChange={(e) => setPriority(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">TTFT SLO (s)</label>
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
                <label className="mb-1 block text-xs font-medium uppercase text-slate-500">TPOT SLO (s)</label>
                <input
                  type="number"
                  step="any"
                  min={0.005}
                  value={tpotSlo}
                  onChange={(e) => setTpotSlo(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
                />
              </div>
            </div>

            <div className="flex flex-wrap gap-2 pt-2">
              <button
                type="submit"
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500"
              >
                <Send className="h-4 w-4" />
                Stream Prompt
              </button>
              <button
                type="button"
                onClick={() => batchMut.mutate()}
                disabled={batchMut.isPending}
                className="inline-flex items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-sm font-medium text-sky-700 hover:bg-sky-500/25 dark:text-sky-300"
              >
                <Zap className="h-4 w-4" />
                Send 4 Concurrent Requests
              </button>
            </div>
          </form>

          {streamingText && (
            <div className="mt-4 rounded-lg border border-teal-500/30 bg-teal-500/5 p-3">
              <div className="mb-1 flex items-center justify-between text-xs text-teal-600 dark:text-teal-400">
                <span className="flex items-center gap-1 font-medium">
                  <Sparkles className="h-3.5 w-3.5" />
                  Live Stream {streamingReqId ? `(req #${streamingReqId})` : ''}
                </span>
              </div>
              <pre className="whitespace-pre-wrap font-mono text-xs text-slate-800 dark:text-slate-200">{streamingText}</pre>
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Request Lifecycle & Responses"
          description="Live state transitions (waiting -> running -> finished), predictions, and generated text."
          className="lg:col-span-7"
        >
          <div className="space-y-3">
            {(reqList?.requests ?? []).length === 0 ? (
              <div className="py-12 text-center text-sm text-slate-500">
                No requests submitted in this session yet.
              </div>
            ) : (
              (reqList?.requests ?? []).map((r) => (
                <div key={r.req_id} className="glass-subtle p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold">req #{r.req_id}</span>
                      <StatusPill tone={r.state === 'finished' ? 'emerald' : r.state === 'running' ? 'sky' : 'amber'}>
                        {r.state}
                      </StatusPill>
                      <StatusPill tone="slate">{r.task}</StatusPill>
                      <span className="text-xs text-slate-500">
                        prompt {r.prompt_len} tok · pred {r.predicted_output_len?.toFixed(0) ?? '—'} [{r.predicted_q10?.toFixed(0) ?? '—'}–{r.predicted_q90?.toFixed(0) ?? '—'}]
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-slate-500">
                        {r.num_generated}/{r.max_output_tokens} tok
                        {r.ttft_s != null ? ` · TTFT ${(r.ttft_s * 1000).toFixed(1)}ms` : ''}
                        {r.tpot_s != null ? ` · TPOT ${(r.tpot_s * 1000).toFixed(1)}ms` : ''}
                      </span>
                      {r.state !== 'finished' && (
                        <button
                          onClick={() => cancelMut.mutate(r.req_id)}
                          className="inline-flex items-center gap-1 rounded border border-rose-500/40 px-2 py-0.5 text-xs text-rose-500 hover:bg-rose-500/10"
                        >
                          <Square className="h-3 w-3" /> Cancel
                        </button>
                      )}
                    </div>
                  </div>
                  <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">
                    <span className="font-semibold">Prompt:</span> {r.prompt_text}
                  </p>
                  {r.generated_text && (
                    <div className="mt-2 rounded border border-slate-200/70 bg-white/60 p-2 font-mono text-xs text-slate-800 dark:border-slate-700/70 dark:bg-slate-950/60 dark:text-slate-200">
                      {r.generated_text}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
