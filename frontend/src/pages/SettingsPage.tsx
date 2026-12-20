import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Boxes, CheckCircle2, Cpu, Gauge, Save } from 'lucide-react';
import { apiFetch } from '../api/client';
import { OperationError, SectionHeading } from '../components/Operations';
import './settings.css';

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
  const { data, error, isPending } = useQuery<SettingsData>({
    queryKey: ['settings'],
    queryFn: () => apiFetch('/api/v1/settings'),
  });

  const [schedulerName, setSchedulerName] = useState('harp');
  const [modelId, setModelId] = useState('tiny-random');
  const [numBlocks, setNumBlocks] = useState(256);
  const [ttftSlo, setTtftSlo] = useState(2.0);
  const [tpotSlo, setTpotSlo] = useState(0.10);
  const [tokenBudget, setTokenBudget] = useState(512);
  const [submittedBudget, setSubmittedBudget] = useState(512);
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
    onMutate: () => setSavedMsg(null),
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
      setSubmittedBudget(tokenBudget);
      setSavedMsg('Configuration validated and applied to live worker.');
      return Promise.all([
        qc.invalidateQueries({ queryKey: ['settings'] }),
        qc.invalidateQueries({ queryKey: ['status'] }),
      ]);
    },
  });

  const dirty = data && (schedulerName !== data.scheduler_name || modelId !== data.model_id ||
    numBlocks !== data.num_blocks || ttftSlo !== data.ttft_slo || tpotSlo !== data.tpot_slo || tokenBudget !== submittedBudget);
  const schedulers = data?.available_schedulers ?? ['static', 'dynamic', 'continuous', 'chunked', 'adaptive', 'harp', 'rl'];
  const models = data?.available_models ?? ['tiny-random', 'distilgpt2', 'gpt2'];

  return <div className="atlas-stack settings-page">
    <header className="page-intro">
      <div>
        <h1>Platform Settings</h1>
        <p>Configure active scheduling policy, inference model adapter, KV-cache capacity, and SLO targets.</p>
      </div>
      <span className="ops-tag">Backend: {data?.backend ?? '—'}</span>
    </header>
    <OperationError error={error} />
    <section className="atlas-card ops-card settings-current">
      <h2 className="atlas-section-title">Current Configuration</h2>
      {data ? <dl>
        <div><dt>Scheduling policy</dt><dd>{data.scheduler_name}</dd></div>
        <div><dt>Inference model</dt><dd>{data.model_id}</dd></div>
        <div><dt>KV-cache capacity</dt><dd><span>{data.num_blocks}</span> blocks</dd></div>
        <div><dt>Backend</dt><dd>{data.backend ?? '—'}</dd></div>
      </dl> : <p role="status">{isPending ? 'Loading configuration…' : 'Configuration unavailable.'}</p>}
    </section>
    <section className="atlas-card ops-card atlas-stack">
      <SectionHeading title="Runtime Serving Worker Configuration"
        description="Validated server-side before reconfiguring the live serving engine."
        actions={dirty && <span className="ops-tag" data-tone="gold">Unsaved edits</span>} />
      <fieldset disabled={saveMut.isPending || isPending} className="settings-form" onChange={() => setSavedMsg(null)}>
        <section>
          <h3><Cpu size={19} />Execution Environment</h3>
          <label className="ops-field">Scheduling Policy
            <select value={schedulerName} onChange={e => setSchedulerName(e.target.value)}>
              {schedulers.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <label className="ops-field">Inference Model
            <select value={modelId} onChange={e => setModelId(e.target.value)}>
              {models.map(m => <option key={m} value={m}>{m}</option>)}
            </select>
          </label>
        </section>
        <section>
          <h3><Boxes size={19} />Memory & Token Budget</h3>
          <label className="ops-field">KV-Cache Capacity (blocks × 16 tok)
            <input type="number" min={16} max={32768} value={numBlocks} onChange={e => setNumBlocks(Number(e.target.value))} />
            <small>{(numBlocks * 16).toLocaleString()} logical token slots</small>
          </label>
          <label className="ops-field">Chunked Fixed Budget (if chunked)
            <input type="number" min={16} value={tokenBudget} onChange={e => setTokenBudget(Number(e.target.value))} />
            <small>Starts at 512. The server does not return the current budget.</small>
          </label>
        </section>
        <section>
          <h3><Gauge size={19} />Service Level Objectives</h3>
          <label className="ops-field">TTFT SLO (seconds)
            <input type="number" min={0.1} step={0.1} value={ttftSlo} onChange={e => setTtftSlo(Number(e.target.value))} />
            <small>Time to first token.</small>
          </label>
          <label className="ops-field">TPOT SLO (seconds)
            <input type="number" min={0.005} step="any" value={tpotSlo} onChange={e => setTpotSlo(Number(e.target.value))} />
            <small>Time per output token.</small>
          </label>
        </section>
      </fieldset>
      <OperationError error={saveMut.error} />
      <div className="ops-row settings-apply">
        <div role="status">{savedMsg && <><CheckCircle2 size={17} />{savedMsg}</>}</div>
        <button type="button" className="ops-button primary" aria-busy={saveMut.isPending} onClick={() => saveMut.mutate()} disabled={saveMut.isPending || isPending}>
          <Save size={17} />{saveMut.isPending ? 'Applying...' : 'Validate & Apply Configuration'}
        </button>
      </div>
    </section>
  </div>;
}
