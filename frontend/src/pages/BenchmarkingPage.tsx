import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check, Play } from 'lucide-react';
import { apiFetch } from '../api/client';
import { OperationError, SectionHeading } from '../components/Operations';
import { metric, modeLabel } from './benchmarkMetrics';

interface Job {
  id: string;
  execution_mode: string;
  status: string;
  progress?: number;
  error?: string;
  rows?: Array<Record<string, string | number>>;
}

const ALL_POLICIES = ['static', 'dynamic', 'continuous', 'chunked', 'adaptive', 'harp', 'rl'];

export function BenchmarkingPage({ visible = true }: { visible?: boolean }) {
  const qc = useQueryClient();
  const [name] = useState('HARP-Batch vs Baselines');
  const [mode, setMode] = useState<'discrete_event_simulation' | 'measured_trace_replay'>('discrete_event_simulation');
  const [selectedPolicies, setSelectedPolicies] = useState<string[]>(['continuous', 'chunked', 'adaptive', 'harp']);
  const [rate, setRate] = useState(4.5);
  const [numRequests, setNumRequests] = useState(120);
  const [burstiness, setBurstiness] = useState(1.0);
  const [seed, setSeed] = useState(0);
  const [numBlocks, setNumBlocks] = useState(2048);
  const [hardware, setHardware] = useState('A100-40GB');
  const [infModel, setInfModel] = useState('Llama-2-7B');
  const [ttftSlo] = useState(2.0);
  const [tpotSlo] = useState(0.10);

  const { data: jobsData, error, isPending } = useQuery<{ jobs: Job[] }>({
    enabled: visible,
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

  if (!visible) return null;
  const replay = mode === 'measured_trace_replay';
  return <div className="atlas-stack">
    <SectionHeading title="Controlled Benchmarking"
      description="Execute simulation sweeps or measured PyTorch trace replays across original and HARP-Batch policies."
      actions={<span className="ops-tag" data-tone={replay ? 'violet' : 'gold'}>{modeLabel(mode)}</span>} />
    <section className="atlas-card ops-card atlas-stack">
      <SectionHeading title="Experiment Configuration" description="Identical seeds, workloads, and SLO thresholds are shared across every selected policy." />
      <div className="experiment-fields">
        <label className="ops-field">Execution Mode
          <select value={mode}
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
          >
            <option value="discrete_event_simulation">Discrete-Event Simulation</option>
            <option value="measured_trace_replay">Measured Trace Replay (PyTorch)</option>
          </select>
        </label>
        <label className="ops-field">Hardware preset
          <select value={hardware} onChange={e => setHardware(e.target.value)}>
            <option value="A100-40GB">A100-40GB</option><option value="L4-24GB">L4-24GB</option>
          </select>
        </label>
        <label className="ops-field">Inference Model
          <select value={infModel} onChange={e => setInfModel(e.target.value)}>
            <option value="Llama-2-7B">Llama-2-7B</option><option value="TinyLlama-1.1B">TinyLlama-1.1B</option><option value="tiny-random">tiny-random</option><option value="gpt2">gpt2</option>
          </select>
        </label>
        <label className="ops-field">Arrival rate (req/s)
          <input type="number" step={0.5} value={rate} onChange={e => setRate(Number(e.target.value))} />
        </label>
        <label className="ops-field">Burst CV
          <input type="number" step={0.5} value={burstiness} onChange={e => setBurstiness(Number(e.target.value))} />
        </label>
        <label className="ops-field">Requests
          <input type="number" value={numRequests} onChange={e => setNumRequests(Number(e.target.value))} />
        </label>
        <label className="ops-field">Seed
          <input type="number" value={seed} onChange={e => setSeed(Number(e.target.value))} />
        </label>
        <label className="ops-field">KV blocks
          <input type="number" value={numBlocks} onChange={e => setNumBlocks(Number(e.target.value))} />
        </label>
      </div>
      <p className="atlas-subtitle">{replay
        ? 'PyTorch replays up to 60 requests and 512 KV blocks on available CUDA or CPU hardware. The backend maps the requested model.'
        : 'The hardware and model presets describe a simulation.'}</p>
      <fieldset className="experiment-policies">
        <legend>Scheduling policies <span>· {selectedPolicies.length} selected</span></legend>
        <div className="ops-actions">
          {ALL_POLICIES.map(policy => <button key={policy} type="button" className="ops-button"
            aria-pressed={selectedPolicies.includes(policy)} onClick={() => togglePolicy(policy)}>
            {selectedPolicies.includes(policy) && <Check size={15} />}{policy}
          </button>)}
        </div>
      </fieldset>
      <div className="ops-row experiment-run">
        <div>{name}<p className="atlas-subtitle">TTFT SLO {ttftSlo.toFixed(1)} s · TPOT SLO {tpotSlo.toFixed(2)} s</p></div>
        <button className="ops-button primary" onClick={() => runMut.mutate()} disabled={runMut.isPending}>
          <Play size={16} />{runMut.isPending ? 'Submitting…' : 'Run Controlled Experiment'}
        </button>
      </div>
      <OperationError error={runMut.error} />
    </section>
    <OperationError error={error} />
    {isPending ? <p role="status">Loading experiments…</p> : jobsData?.jobs.length === 0 &&
      <p className="atlas-card ops-empty">No experiments to display.</p>}
    {jobsData?.jobs.map(job => <Experiment key={job.id} job={job} />)}
  </div>;
}

function Experiment({ job }: { job: Job }) {
  const percent = job.progress == null ? null : Math.round(job.progress * 100);
  return <section className="atlas-card ops-card atlas-stack">
    <SectionHeading title={`Experiment ${job.id}`} description={modeLabel(job.execution_mode)}
      actions={<div className="ops-actions">
        {percent != null && <><progress value={percent} max={100} aria-label="Experiment progress" />{percent}%</>}
        <span className="ops-tag" data-tone={job.status}>{job.status}</span>
      </div>} />
    {job.error && <OperationError error={job.error} />}
    {!!job.rows?.length && <div className="ops-scroll">
      <table className="ops-table metrics-table" aria-label={`Results for ${job.id}`}>
        <thead><tr>
          <th>Scheduler</th><th>Throughput (tok/s)</th><th>Goodput (req/s)</th><th>SLO (%)</th>
          <th>P99 TTFT (s)</th><th>P99 TPOT (ms)</th><th>P99 ITL (ms)</th><th>Preemptions</th>
        </tr></thead>
        <tbody>{job.rows.map((r, i) => <tr key={i}>
          <td>{r.scheduler}</td><td>{metric(r.throughput_tok_s, 1)}</td><td>{metric(r.goodput_req_s, 3)}</td>
          <td>{metric(r.slo_attainment, 1, 100, '%')}</td><td>{metric(r.ttft_p99, 3)}</td>
          <td>{metric(r.tpot_p99, 2, 1000)}</td><td>{metric(r.itl_p99, 2, 1000)}</td><td>{r.preemptions ?? '—'}</td>
        </tr>)}</tbody>
      </table>
    </div>}
  </section>;
}
