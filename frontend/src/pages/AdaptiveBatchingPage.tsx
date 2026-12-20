import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, History, Radio } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { SchedulingDecision } from '../api/client';
import { Star } from '../components/Star';
import './batching.css';

type Decision = SchedulingDecision;

const ms = (seconds: number) => Number.isFinite(seconds) ? seconds * 1000 : null;
const percent = (ratio: number) => Number.isFinite(ratio) ? ratio * 100 : null;
const compact = (value: number) => Number(value.toPrecision(5)).toString();

function Value({ value, unit = '', exact = false }: { value: number | null; unit?: string; exact?: boolean }) {
  if (value == null || !Number.isFinite(value)) return <span className="batch-unavailable">Unavailable</span>;
  const suffix = value === 1 && (unit === ' tokens' || unit === ' blocks') ? unit.slice(0, -1) : unit;
  return <span className="batch-value" title={`${value}${suffix}`}>{exact ? value : compact(value)}{suffix}</span>;
}

function RequestIds({ ids }: { ids: number[] }) {
  if (!ids) return <>Unavailable</>;
  return ids.length ? ids.map(id => <code key={id}>#{id}</code>) : <>None</>;
}

function DecisionDetails({ decision: d }: { decision: Decision }) {
  const metrics = [
    ['Token budget', d.selected_budget, ' tokens'],
    ['Predicted step', ms(d.predicted_step_s), ' ms'],
    ['Measured step', ms(d.measured_step_s), ' ms'],
    ['KV reserved', d.kv_reserved_blocks, ' blocks'],
    ['Prefill', d.prefill_tokens, ' tokens'],
    ['Decode', d.decode_tokens, ' tokens'],
    ['SLO pressure', percent(d.slo_pressure), '%'],
    ['Roofline knee', d.roofline_knee_tokens, ' tokens'],
  ] as const;
  return (
    <article className="iteration-detail">
      <div className="batch-heading">
        <h3>Iteration #{d.iteration}</h3>
        <code>{d.controller_mode || 'Mode unavailable'}</code>
        <span>{d.policy || 'Policy unavailable'} · {d.execution_mode || 'Execution mode unavailable'}</span>
        {Number.isFinite(d.timestamp) && <time>{new Date(d.timestamp * 1000).toLocaleString()}</time>}
      </div>
      <p className="iteration-explanation">{d.explanation || 'Controller rationale unavailable.'}</p>
      <dl className="iteration-metrics">
        {metrics.map(([label, value, unit]) => (
          <div key={label}><dt>{label}</dt><dd><Value value={value} unit={unit} /></dd></div>
        ))}
      </dl>
      <dl className="iteration-requests">
        <dt>Selected requests</dt><dd><RequestIds ids={d.selected_req_ids} /></dd>
        <dt>Rejected requests</dt><dd>
          <RequestIds ids={d.rejected_req_ids} />
          {!!d.rejected_req_ids?.length && <span>Still waiting · Per-request reasons unavailable</span>}
        </dd>
        <dt>Preempted requests</dt><dd><RequestIds ids={d.preempted_req_ids} /></dd>
        <dt>Sequences</dt><dd><Value value={d.active_seqs} unit=" active" /> · <Value value={d.waiting_seqs} unit=" waiting" /></dd>
        <dt>KV allocation</dt><dd>
          <Value value={d.kv_allocated_blocks} /> / <Value value={d.kv_total_blocks} unit=" blocks" /> · <Value value={percent(d.kv_util)} unit="%" />
        </dd>
        <dt>Predicted compute / memory</dt><dd>
          <Value value={ms(d.predicted_compute_s)} unit=" ms" /> / <Value value={ms(d.predicted_memory_s)} unit=" ms" />
        </dd>
      </dl>
      <details className="iteration-source">
        <summary>Exact decision values</summary>
        <pre>{JSON.stringify(d, null, 2)}</pre>
      </details>
    </article>
  );
}

const chartSeries = {
  tokens: [
    { key: 'budget', label: 'Token budget', color: '#E6CDA0', dash: '' },
    { key: 'knee', label: 'Roofline knee', color: '#A7D1BB', dash: '6 4' },
    { key: 'prefill', label: 'Prefill', color: '#C4A7EB', dash: '2 3' },
    { key: 'decode', label: 'Decode', color: '#9ACDE1', dash: '8 3 2 3' },
  ],
  ms: [
    { key: 'measured', label: 'Measured step', color: '#E6CDA0', dash: '' },
    { key: 'predicted', label: 'Predicted step', color: '#9ACDE1', dash: '6 4' },
    { key: 'compute', label: 'Compute', color: '#C4A7EB', dash: '2 3' },
    { key: 'memory', label: 'Memory', color: '#A7D1BB', dash: '8 3 2 3' },
  ],
} as const;

function chartPoint(d: Decision) {
  return {
    iteration: d.iteration,
    budget: d.selected_budget, knee: d.roofline_knee_tokens, prefill: d.prefill_tokens, decode: d.decode_tokens,
    measured: ms(d.measured_step_s), predicted: ms(d.predicted_step_s),
    compute: ms(d.predicted_compute_s), memory: ms(d.predicted_memory_s),
  };
}

const axis = { tick: { fill: 'var(--batch-tick)', fontSize: 11 }, axisLine: false, tickLine: false, tickMargin: 7 };

function ControllerChart({ data, unit, selected }: {
  data: ReturnType<typeof chartPoint>[];
  unit: keyof typeof chartSeries;
  selected?: number;
}) {
  const [hidden, setHidden] = useState<string[]>([]);
  const series = chartSeries[unit];
  const title = unit === 'tokens' ? 'Token Budget Adaptation Over Iterations' : 'Roofline Compute vs Memory & Measured Latency';
  const available = series.filter(({ key }) => data.some(point => point[key] != null));
  const visible = available.filter(({ key }) => !hidden.includes(key));
  return (
    <article className="controller-chart">
      <h3>{title}</h3>
      <div className="controller-legend" role="group" aria-label={`${title} series`}>
        {series.map(({ key, label, color, dash }) => {
          const missing = data.length > 0 && !data.some(point => point[key] != null);
          const enabled = !hidden.includes(key);
          return (
            <button key={key} type="button" aria-pressed={enabled} disabled={missing}
              title={missing ? 'Unavailable' : `${enabled ? 'Hide' : 'Show'} ${label}`}
              onClick={() => setHidden(enabled ? [...hidden, key] : hidden.filter(k => k !== key))}>
              <svg width="18" height="4" aria-hidden="true">
                <path d="M0 2H18" stroke={color} strokeDasharray={dash} strokeWidth={2} />
              </svg>
              {label}{missing && ' (unavailable)'}
            </button>
          );
        })}
      </div>
      {!visible.length ? (
        <p>{!available.length ? 'Awaiting scheduler telemetry' : 'Choose a series above to display its values.'}</p>
      ) : (
        <ResponsiveContainer width="100%" height={218}>
          <LineChart data={data} accessibilityLayer title={title} margin={{ top: 16, right: 16, bottom: 6 }}>
            <CartesianGrid stroke="var(--batch-grid)" strokeDasharray="3 4" vertical={false} />
            <XAxis {...axis} dataKey="iteration" minTickGap={12} height={44}
              label={{ value: 'Iteration', position: 'insideBottom', offset: -4, fill: 'var(--batch-tick)', fontSize: 11 }} />
            <YAxis {...axis} width={60} allowDecimals={unit === 'ms'} tickFormatter={compact}
              label={{ value: unit, angle: -90, position: 'insideLeft', fill: 'var(--batch-tick)', fontSize: 11 }} />
            <Tooltip isAnimationActive={false} formatter={(v: number) => compact(v)} labelFormatter={n => `Iteration #${n}`}
              contentStyle={{ background: '#050D0A', border: '1px solid #526A5E', color: '#F1E8D5', borderRadius: 8, fontSize: 12 }} />
            {selected != null && <ReferenceLine x={selected} stroke="#E6CDA0" strokeDasharray="4 3" />}
            {visible.map(({ key, label, color, dash }) => (
              <Line key={key} dataKey={key} name={label} unit={` ${unit}`} type={key === 'budget' ? 'stepAfter' : 'linear'}
                stroke={color} strokeDasharray={dash} strokeWidth={2} isAnimationActive={false}
                dot={data.length <= 2 || data.filter(point => point[key] != null).length === 1} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      )}
    </article>
  );
}

function CandidateTable({ decision }: { decision: Decision }) {
  const [exact, setExact] = useState(false);
  const candidates = decision.candidates;
  if (!candidates?.length) return <p className="batch-empty">Candidate evaluations unavailable for iteration #{decision.iteration}.</p>;
  // The controller can clamp its final budget. There is no independent winner ID.
  const match = candidates.find(c => c.budget != null && c.budget === decision.selected_budget);
  return (
    <>
      <div className="batch-heading candidate-description">
        <span>{match ? 'Gold marks the selected budget.' : 'No candidate matches the reported budget.'} Lower objective scores are better.</span>
        <label><input type="checkbox" checked={exact} onChange={event => setExact(event.target.checked)} /> Full precision</label>
        <span className="candidate-scroll-hint">Scroll sideways for all 13 columns.</span>
      </div>
      <div className="candidate-viewport" tabIndex={0} role="region" aria-label="Candidate budget table">
        <table>
          <thead><tr>
            <th>Budget</th><th>Prefill</th><th>Decode</th><th>Predicted step (ms)</th>
            <th>TTFT risk</th><th>TPOT risk</th><th>KV pressure</th><th>Objective score</th><th>Feasibility</th>
            <th>Predicted compute (ms)</th><th>Predicted memory (ms)</th><th>Preemption risk</th><th>Reason</th>
          </tr></thead>
          <tbody>
            {candidates.map((c, index) => (
              <tr key={index} className={c === match ? 'budget-match' : undefined}>
                <th scope="row">
                  {c === match && <span><Star size={13} /> Selected</span>}
                  <Value value={c.budget} exact />
                </th>
                <td><Value value={c.prefill_tokens} exact /></td>
                <td><Value value={c.decode_tokens} exact /></td>
                <td><Value value={ms(c.predicted_step_s)} exact={exact} /></td>
                <td><Value value={c.ttft_risk} exact={exact} /></td>
                <td><Value value={c.tpot_risk} exact={exact} /></td>
                <td><Value value={c.kv_pressure} exact={exact} /></td>
                <td><Value value={c.score} exact={exact} /></td>
                <td><span className="budget-state" data-feasible={c.feasible}>
                  {c.feasible == null ? 'Unavailable' : c.feasible ? 'Feasible' : 'Infeasible'}
                </span></td>
                <td><Value value={ms(c.predicted_compute_s)} exact={exact} /></td>
                <td><Value value={ms(c.predicted_memory_s)} exact={exact} /></td>
                <td><Value value={c.preemption_risk} exact={exact} /></td>
                <td>{c.reason || 'Unavailable'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export const AdaptiveBatchingPage = memo(function AdaptiveBatchingPage({ decisions }: { decisions: Decision[] }) {
  // A new runtime can reuse an iteration number. Never rebind a pinned decision to another timestamp.
  const [pin, setPin] = useState<Pick<Decision, 'iteration' | 'timestamp'> | null>(null);
  const index = pin ? decisions.findIndex(d => d.iteration === pin.iteration && d.timestamp === pin.timestamp) : decisions.length - 1;
  const selected = decisions[index];
  const latest = decisions[decisions.length - 1];
  const data = useMemo(() => decisions.map(chartPoint), [decisions]);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const viewport = list.current;
    const target = viewport?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!viewport || !target) return;
    if (target.offsetTop < viewport.scrollTop || target.offsetTop + target.offsetHeight > viewport.scrollTop + viewport.clientHeight) {
      viewport.scrollTop = target.offsetTop;
    }
  }, [selected?.iteration, selected?.timestamp]);

  const empty = pin ? `Iteration #${pin.iteration} is no longer available in this snapshot. Choose another iteration or follow the latest.`
    : 'No iterations available. Waiting for scheduler telemetry.';
  return (
    <>
      <section className="atlas-card batch-section">
        <div className="batch-heading">
          <h2 className="atlas-section-title">Iteration-by-Iteration Scheduling</h2>
          <span>{decisions.length} available</span>
          <button type="button" className="iteration-follow" aria-pressed={!pin} onClick={() => setPin(null)}>
            <Radio size={15} /> Follow latest
          </button>
        </div>
        {decisions.length > 0 && (
          <div className="iteration-controls">
            <label>Jump to iteration
              <select value={selected?.iteration ?? ''} onChange={e => setPin(decisions.find(d => d.iteration === Number(e.target.value)) ?? null)}>
                {!selected && <option value="" disabled>Unavailable</option>}
                {decisions.map(d => <option key={d.iteration} value={d.iteration}>#{d.iteration}</option>)}
              </select>
            </label>
            <button type="button" aria-label="Previous iteration" onClick={() => setPin(decisions[index - 1])} disabled={index <= 0}><ChevronLeft size={17} /></button>
            <button type="button" aria-label="Next iteration" onClick={() => setPin(decisions[index + 1])}
              disabled={index < 0 || index === decisions.length - 1}><ChevronRight size={17} /></button>
            <span>{pin ? `Historical inspection · Latest #${latest.iteration}` : `Latest decision · #${latest.iteration}`}</span>
          </div>
        )}
        <div className="iteration-layout">
          {!!decisions.length && (
            <div className="iteration-list" role="group" aria-label="Iteration history" ref={list}>
              {decisions.slice().reverse().map(d => (
                <button key={d.iteration} type="button" aria-pressed={d === selected} onClick={() => setPin(d)}>
                  <span><History size={14} />Iteration #{d.iteration}</span>
                  <code>{d.controller_mode || 'Unavailable'}</code>
                </button>
              ))}
            </div>
          )}
          {selected ? <DecisionDetails decision={selected} /> : <p className="batch-empty" role="status">{empty}</p>}
        </div>
      </section>
      <section className="batch-controller" id="adaptive-batching">
        <h2 className="atlas-section-title">Adaptive Batching &amp; Token Budget Controller</h2>
        <p className="atlas-subtitle">
          {selected && <>Marked iteration #{selected.iteration}. </>}Toggle a series to compare values at different scales.
        </p>
        <div className="controller-charts">
          <ControllerChart data={data} unit="tokens" selected={selected?.iteration} />
          <ControllerChart data={data} unit="ms" selected={selected?.iteration} />
        </div>
      </section>
      <section className="atlas-card batch-section">
        <div className="batch-heading">
          <h2 className="atlas-section-title">Candidate Budget Evaluation</h2>
          {selected && <span>{pin ? 'Inspected' : 'Latest'} iteration #{selected.iteration}</span>}
        </div>
        {selected ? <CandidateTable decision={selected} /> : <p className="batch-empty">{empty}</p>}
      </section>
    </>
  );
});
