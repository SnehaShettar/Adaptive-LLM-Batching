import React, { useRef, useState } from 'react';
import { useIsMutating, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ArrowDown, Box, CircleCheck, Clock3, Cpu, Layers, LoaderCircle, Radio, Send,
  SlidersHorizontal, Square, Terminal, Workflow, Zap,
} from 'lucide-react';
import { apiFetch, responseError, StatusSnapshot } from '../api/client';
import { useRuntime } from '../api/runtime';
import { LiveExecution } from '../components/LiveExecution';
import { Gold } from '../components/Star';
import './playground.css';

export interface ReqSummary {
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
  cancelled?: boolean;
  timed_out?: boolean;
  error?: string | null;
}

const PRESET_CONCURRENT_PROMPTS = [
  { task: 'chat', max_output_tokens: 32, priority: 1, prompt_text: 'Large language model inference is memory-bandwidth bound during decoding because' },
  { task: 'code', max_output_tokens: 36, priority: 0, prompt_text: 'def binary_search(arr, target): lo, hi = 0, len(arr) - 1; mid =' },
  { task: 'summarize', max_output_tokens: 28, priority: 2, prompt_text: 'In summary, chunked prefill batching improves tail latency by' },
  { task: 'chat', max_output_tokens: 32, priority: -1, prompt_text: 'The roofline compute-to-memory knee in GPU scheduling occurs when' },
];

interface Model {
  model_id: string;
  approx_params: string;
  notes: string;
  smoke_only: boolean;
  max_context: number;
}

type StreamEvent =
  | { type: 'queued' | 'completed'; request: ReqSummary }
  | { type: 'token'; req_id: number; num_generated: number; full_text: string };

function samplingOptions(fields: FormData) {
  const temperature = Number(fields.get('temperature'));
  return {
    temperature,
    top_p: 1,
    greedy: temperature === 0,
    ttft_slo: Number(fields.get('ttft_slo')),
    tpot_slo: Number(fields.get('tpot_slo')),
  };
}

// The gateway may split a single JSON event (or a UTF-8 character) across reads.
async function streamPrompt(fields: FormData, onEvent: (event: StreamEvent) => void) {
  const res = await fetch('/api/v1/inference/submit/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt_text: fields.get('prompt_text'),
      task: fields.get('task'),
      max_output_tokens: Number(fields.get('max_output_tokens')),
      priority: Number(fields.get('priority')),
      ...samplingOptions(fields),
    }),
  });
  if (!res.ok) throw await responseError(res);
  const reader = res.body?.getReader();
  if (!reader) throw new Error('The server did not return a response stream.');
  const decoder = new TextDecoder();
  let buffer = '';
  let completed = false;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split(/\r?\n\r?\n/);
    buffer = events.pop() ?? '';
    for (const line of events) {
      if (!line.startsWith('data:')) continue;
      const event: StreamEvent = JSON.parse(line.slice(5));
      onEvent(event);
      if (event.type === 'completed') completed = true;
    }
  }
  if (!completed) throw new Error('The response stream closed before completion. Check the request status below.');
}

// Use the live token text between history polls, retaining the latest measured timings.
function withStream(history: ReqSummary[], stream: ReqSummary | null) {
  if (!stream) return history;
  const index = history.findIndex(r => r.correlation_id === stream.correlation_id);
  if (index < 0) return [stream, ...history];
  const current = history[index];
  if (current.state === 'finished' || current.num_generated > stream.num_generated) return history;
  const next = history.slice();
  next[index] = stream.state === 'finished' ? stream : {
    ...current,
    num_generated: stream.num_generated,
    generated_text: stream.generated_text,
    state: stream.num_generated > current.num_generated ? stream.state : current.state,
  };
  return next;
}

function RuntimeStrip({ status, modelStatus }: { status?: StatusSnapshot; modelStatus?: string }) {
  return (
    <dl className="pg-runtime atlas-card">
      <div><dt><Layers /> Policy</dt><dd>{status?.scheduler ?? '—'}</dd></div>
      <div><dt><Box /> Model</dt><dd>{modelStatus ?? status?.model_id ?? '—'}</dd></div>
      <div><dt><Cpu /> Device</dt><dd>{status?.device?.toUpperCase() ?? '—'}</dd></div>
      <div><dt><Workflow /> Executor</dt><dd>{status?.backend ?? '—'}</dd></div>
      <div>
        <dt><Radio /> Predictor {status?.fallback_active && <span>Fallback active</span>}</dt>
        <dd>{status?.predictor ?? '—'}</dd>
      </div>
    </dl>
  );
}

function milliseconds(seconds: number | null) {
  return seconds == null ? '—' : `${(seconds * 1000).toFixed(1)} ms`;
}

function RequestCard({ request: r, prompt, streaming, disabled, cancel }: {
  request: ReqSummary;
  prompt?: string;
  streaming: boolean;
  disabled: boolean;
  cancel: () => void;
}) {
  const cancelled = r.cancelled || r.stop_reason === 'cancelled';
  const failed = r.timed_out || r.stop_reason === 'timeout' || r.error || r.state === 'failed';
  const state = failed ? 'failed' : cancelled ? 'cancelled' : streaming ? 'streaming' : r.state;
  const canCancel = !failed && !cancelled && (r.state === 'running' || r.state === 'waiting');
  return (
    <article className="pg-request" aria-label={`Request #${r.req_id}`}>
      <div className="pg-request-head">
        <h3>#{r.req_id}</h3>
        <span className="pg-state" data-state={state}>{state}</span>
        <span>{r.task}</span>
        <span>Priority {r.priority}</span>
        {r.stop_reason && <span>{r.stop_reason}</span>}
        {canCancel && (
          <button type="button" disabled={disabled} onClick={cancel} title={`Cancel request #${r.req_id}`}>
            <Square size={12} /> Cancel
          </button>
        )}
      </div>
      {r.error && <p className="pg-error" role="alert">{r.error}</p>}
      <div className="pg-request-info">
        <span>{!prompt && Array.from(r.prompt_text).length === 240 ? 'Prompt preview' : 'Prompt'} · {r.prompt_len} tokens</span>
        <span>
          Predicted output · {r.predicted_output_len?.toFixed(0) ?? '—'}
          {r.predicted_q10 != null && r.predicted_q90 != null &&
            ` [${r.predicted_q10.toFixed(0)}–${r.predicted_q90.toFixed(0)}]`} tokens
        </span>
      </div>
      <p className="pg-prompt">{prompt ?? r.prompt_text}</p>
      {r.generated_text && <pre aria-label="Generated response">{r.generated_text}</pre>}
      <div className="pg-performance">
        <span>Output <strong>{r.num_generated} / {r.max_output_tokens} tokens</strong></span>
        {r.num_generated != null && r.max_output_tokens > 0 && (
          <progress aria-label="Output tokens" value={r.num_generated} max={r.max_output_tokens} />
        )}
        <span>TTFT <strong>{milliseconds(r.ttft_s)}</strong></span>
        <span>TPOT <strong>{milliseconds(r.tpot_s)}</strong></span>
        <span>End to end <strong>{milliseconds(r.e2e_s)}</strong></span>
      </div>
    </article>
  );
}

export function PlaygroundPage() {
  const qc = useQueryClient();
  const { status, error, modelUnconfirmed } = useRuntime();
  const switching = useIsMutating({ mutationKey: ['switch-model'] }) > 0;
  const [stream, setStream] = useState<ReqSummary | null>(null);
  // The gateway returns 240-character prompt previews. Keep local submissions in memory only.
  const prompts = useRef(new Map<string, string>());

  const supported = useQuery<{ models: Model[] }>({
    queryKey: ['supported-models'],
    queryFn: () => apiFetch('/api/v1/models/supported'),
    refetchInterval: query => query.state.error ? 5000 : false,
  });

  const history = useQuery<{ requests: ReqSummary[] }>({
    queryKey: ['live-requests'],
    queryFn: () => apiFetch('/api/v1/inference/requests?limit=25'),
    refetchInterval: 600,
  });
  const refreshRequests = () => Promise.all([
    qc.invalidateQueries({ queryKey: ['live-requests'] }),
    qc.invalidateQueries({ queryKey: ['status'] }),
  ]);

  const switchModel = useMutation({
    mutationKey: ['switch-model'],
    mutationFn: (model_id: string) =>
      apiFetch<StatusSnapshot>('/api/v1/settings', {
        method: 'POST',
        body: JSON.stringify({ model_id, note: 'Switched model from Playground' }),
      }),
    // The engine sets model_id before constructing its adapter. Keep the
    // warning across navigation if the failed ID is still reported by status.
    onError: (_, modelId) => sessionStorage.setItem('atlas_failed_model', modelId),
    onSuccess: () => {
      sessionStorage.removeItem('atlas_failed_model');
      void qc.invalidateQueries({ queryKey: ['settings'] });
    },
    onSettled: () => qc.invalidateQueries({ queryKey: ['status'] }),
  });

  const batch = useMutation({
    mutationFn: (fields: FormData) =>
      apiFetch<{ requests: { error?: string; correlation_id: string }[] }>('/api/v1/inference/batch', {
        method: 'POST',
        body: JSON.stringify({
          requests: PRESET_CONCURRENT_PROMPTS.map(p => ({ ...p, ...samplingOptions(fields) })),
        }),
      }),
    onSettled: refreshRequests,
  });

  const cancel = useMutation({
    mutationFn: (reqId: number) =>
      apiFetch(`/api/v1/inference/cancel/${reqId}`, { method: 'POST' }),
    onSettled: refreshRequests,
  });

  const submit = useMutation({
    mutationFn: (fields: FormData) => streamPrompt(fields, event => {
      if (event.type === 'token') {
        setStream(current => current?.req_id === event.req_id ? {
          ...current, generated_text: event.full_text, num_generated: event.num_generated, state: 'running',
        } : current);
      } else {
        setStream(event.request);
        if (event.type === 'queued') {
          prompts.current.set(event.request.correlation_id, String(fields.get('prompt_text')));
          if (prompts.current.size > 25) prompts.current.delete(prompts.current.keys().next().value!);
          void refreshRequests();
        }
      }
    }),
    onSettled: async () => {
      await refreshRequests();
      setStream(null);
    },
  });

  const runtime = error ? undefined : status;
  const models = supported.data?.models ?? [];
  const modelId = switchModel.isPending ? switchModel.variables : runtime?.model_id;
  const model = models.find(m => m.model_id === modelId);
  const requests = withStream(history.data?.requests ?? [], stream);
  const busy = submit.isPending || batch.isPending || !!runtime?.active_requests || !!runtime?.waiting_requests
    || requests.some(r => r.state === 'waiting' || r.state === 'running');
  const unconfirmed = modelUnconfirmed || (switchModel.isError && switchModel.variables === modelId);
  const disabled = !runtime || switching || unconfirmed;

  function sendBatch(form: HTMLFormElement) {
    // The four presets supply their own prompts, limits, tasks and priorities.
    for (const name of ['temperature', 'ttft_slo', 'tpot_slo']) {
      if (!(form.elements.namedItem(name) as HTMLInputElement).reportValidity()) return;
    }
    batch.mutate(new FormData(form));
  }

  return (
    <div className="atlas-stack pg-page">
      <RuntimeStrip status={runtime} modelStatus={switching ? 'Loading…' : unconfirmed ? 'Load failed' : undefined} />
      <section className="atlas-card pg-section" aria-labelledby="pg-config">
        <h2 className="atlas-section-title" id="pg-config">
          <SlidersHorizontal /> Prompt &amp; Scheduling Configuration
        </h2>
        <form className="pg-form" onSubmit={e => {
          e.preventDefault();
          if (!disabled && !submit.isPending) submit.mutate(new FormData(e.currentTarget));
        }}>
          <div className="pg-wide">
            <div className="pg-label-row">
              <label htmlFor="pg-model">Inference Model</label>
              {model?.max_context && <small>Context limit · {model.max_context.toLocaleString()} tokens</small>}
            </div>
            <select id="pg-model" value={modelId ?? ''} aria-describedby="pg-model-note"
              disabled={!runtime || !models.length || busy || switching}
              onChange={e => switchModel.mutate(e.target.value)}>
              {!model && <option value={modelId ?? ''}>{modelId ?? (supported.isPending ? 'Loading models…' : 'Model unavailable')}</option>}
              {models.map(m => (
                <option key={m.model_id} value={m.model_id} title={m.notes}>
                  {m.model_id} ({m.approx_params}){m.smoke_only ? ' · Test only' : ''}
                </option>
              ))}
            </select>
            <p className="pg-note" id="pg-model-note" role="status">
              {switching ? 'Loading model weights and tokenizer…'
                : busy ? 'Model switching is paused while requests are in progress.'
                : unconfirmed ? 'Model loading failed. Select another model before submitting.'
                : model?.smoke_only ? 'This model uses random weights. Its output may be incoherent.' : model?.notes}
            </p>
            {supported.error && <p className="pg-error" role="alert">{supported.error.message}</p>}
            {switchModel.error && <p className="pg-error" role="alert">{switchModel.error.message}</p>}
          </div>
          <div className="pg-wide">
            <label htmlFor="pg-prompt">Prompt</label>
            <textarea id="pg-prompt" name="prompt_text" required rows={3} placeholder="Enter a prompt…"
              defaultValue="Adaptive token budgeting balances time-to-first-token and time-per-output-token by" />
          </div>
          <div>
            <label htmlFor="pg-task">Task Type</label>
            <select id="pg-task" name="task" defaultValue="chat">
              <option value="chat">chat</option>
              <option value="summarize">summarize</option>
              <option value="code">code</option>
              <option value="reasoning">reasoning</option>
            </select>
          </div>
          <div>
            <label htmlFor="pg-max">Maximum Output Tokens</label>
            <input id="pg-max" name="max_output_tokens" type="number" required min={1} max={512} defaultValue={32} />
          </div>
          <div>
            <div className="pg-label-row">
              <label htmlFor="pg-temp">Temperature</label>
              <small id="pg-greedy">0 = Greedy Decoding</small>
            </div>
            <input id="pg-temp" name="temperature" aria-describedby="pg-greedy" type="number" required
              min={0} max={2} step={0.1} defaultValue={0.7} />
          </div>
          <div>
            <div className="pg-label-row">
              <label htmlFor="pg-priority">Priority</label>
              <small>−10 to 10</small>
            </div>
            <input id="pg-priority" name="priority" type="number" required min={-10} max={10} defaultValue={0} />
          </div>
          <div>
            <label htmlFor="pg-ttft" title="Time to first token">TTFT SLO (s)</label>
            <input id="pg-ttft" name="ttft_slo" type="number" required min={0.1} max={60} step={0.1} defaultValue={2} />
          </div>
          <div>
            <label htmlFor="pg-tpot" title="Time per output token">TPOT SLO (s)</label>
            <input id="pg-tpot" name="tpot_slo" type="number" required min={0.005} max={5} step="any" defaultValue={0.1} />
          </div>
          <div className="pg-wide pg-actions">
            <button type="submit" className="pg-primary" disabled={disabled || submit.isPending}>
              <Send stroke="url(#pg-metal)"><defs><Gold id="pg-metal" /></defs></Send>
              {submit.isPending ? (stream ? 'Streaming…' : 'Submitting…') : 'Stream Prompt'}
            </button>
            <button type="button" disabled={disabled || batch.isPending} onClick={e => sendBatch(e.currentTarget.form!)}
              title="Run four preset prompts using the current temperature and latency targets">
              <Zap fill="url(#pg-metal)" />
              {batch.isPending ? 'Submitting…' : 'Send 4 Concurrent Requests'}
            </button>
            {requests.length > 0 && <a href="#pg-responses">View responses <ArrowDown size={14} /></a>}
          </div>
        </form>
        {submit.error && <p className="pg-error" role="alert">{submit.error.message}</p>}
        {batch.error && <p className="pg-error" role="alert">{batch.error.message}</p>}
        {batch.data?.requests.map(r => r.error && (
          <p key={r.correlation_id} className="pg-error" role="alert">{r.correlation_id} · {r.error}</p>
        ))}
      </section>

      <LiveExecution requests={history.error || error ? [] : requests} />

      <section className="atlas-card pg-section" aria-labelledby="pg-responses">
        <h2 className="atlas-section-title" id="pg-responses"><Terminal /> Request Lifecycle &amp; Responses</h2>
        <dl className="pg-counts">
          <div><dt><Clock3 /> Waiting</dt><dd>{runtime?.waiting_requests ?? '—'}</dd></div>
          <div><dt><LoaderCircle /> Running</dt><dd>{runtime?.active_requests ?? '—'}</dd></div>
          <div><dt><CircleCheck /> Finished</dt><dd>{runtime?.completed_requests ?? '—'}</dd></div>
        </dl>
        {runtime && (runtime.cancelled_requests > 0 || runtime.failed_requests > 0) && (
          <p className="pg-note">Failed {runtime.failed_requests} · Cancelled {runtime.cancelled_requests}</p>
        )}
        {cancel.error && <p className="pg-error" role="alert">{cancel.error.message}</p>}
        {history.error && <p className="pg-error" role="alert">{history.error.message}</p>}
        {history.isPending && <p className="pg-note" role="status">Loading requests…</p>}
        {(history.error || error) && requests.length > 0 && <p className="pg-note">Last available responses</p>}
        {history.isSuccess && !error && requests.length === 0 && (
          <div className="pg-empty">
            <Terminal />
            <h3>Awaiting inference requests</h3>
            <p className="atlas-subtitle">Submit a prompt to begin inference execution.</p>
          </div>
        )}
        {requests.map(r => (
          <RequestCard key={r.correlation_id} request={r} prompt={prompts.current.get(r.correlation_id)}
            streaming={stream?.correlation_id === r.correlation_id && r.state === 'running' && r.num_generated > 0}
            disabled={!runtime || !!history.error || (cancel.isPending && cancel.variables === r.req_id)}
            cancel={() => cancel.mutate(r.req_id)} />
        ))}
      </section>
    </div>
  );
}
