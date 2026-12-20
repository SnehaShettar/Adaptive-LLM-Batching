import { useEffect, useState } from 'react';
import { useLocation } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity, Boxes, ChartNoAxesColumn, ChevronDown, Clock3, Gauge, Layers, ListOrdered,
  MemoryStick, Scale, Target, Timer, Workflow,
} from 'lucide-react';
import { apiFetch, type SchedulingDecision } from '../api/client';
import { useRuntime } from '../api/runtime';
import { Circuit, MotionButton } from '../components/Circuit';
import { Orb } from '../components/Orb';
import { Star } from '../components/Star';
import { WorkspaceHeader } from '../components/Workspace';
import { AdaptiveBatchingPage } from './AdaptiveBatchingPage';
import './scheduler.css';

interface QueueItem {
  req_id: number;
  correlation_id: string;
  task: string;
  state: string;
  priority: number;
  prompt_len: number;
  num_computed: number;
  num_generated: number;
  pending: number;
  max_output_tokens: number;
  predicted_output_len: number | null;
  predicted_q10: number | null;
  predicted_q50: number | null;
  predicted_q90: number | null;
  predicted_rank: number | null;
  wait_time_s: number;
  aging_boost: number;
  remaining_work_est: number;
  blocks_held: number;
  num_preemptions: number;
  prompt_preview: string;
}

interface Snapshot {
  iteration: number;
  scheduler: string;
  waiting: QueueItem[];
  running: QueueItem[];
  decisions: SchedulingDecision[];
}

const emptyHistory: SchedulingDecision[] = [];
const ms = (s: number) => Number.isFinite(s) ? Number((s * 1000).toPrecision(3)) : '—';
const pct = (n: number) => Number.isFinite(n) ? (n * 100).toFixed(1) + '%' : '—';

function SchedulerMetrics({ decision: d }: { decision?: SchedulingDecision }) {
  // SchedulerOutput.num_decode counts single-token decode items. Each other
  // selected item is one prefill, regardless of the size of its token chunk.
  const composition = d && d.selected_req_ids?.length >= d.decode_tokens
    ? `${d.selected_req_ids.length - d.decode_tokens}P + ${d.decode_tokens}D` : '—';
  return <div className="workspace-kpis scheduler-metrics">
    <section className="atlas-card workspace-metric">
      <h2>Current Token Budget <Layers size={18} /></h2>
      <div className="workspace-value">{d?.selected_budget ?? '—'}<small>tokens</small></div>
      <p>Roofline knee · {d?.roofline_knee_tokens ?? '—'} tokens</p>
    </section>
    <section className="atlas-card workspace-metric">
      <h2>Batch Composition <Boxes size={18} /></h2>
      <div className="workspace-value" title="Prefill and decode requests">{composition}</div>
      <p>Tokens · {d?.prefill_tokens ?? '—'} prefill · {d?.decode_tokens ?? '—'} decode</p>
    </section>
    <section className="atlas-card workspace-metric">
      <h2>Compute vs Memory Time <Timer size={18} /></h2>
      <div className="workspace-value" title="Predicted compute and memory time">
        {d ? ms(d.predicted_compute_s) : '—'} / {d ? ms(d.predicted_memory_s) : '—'}<small>ms</small>
      </div>
      <p>Predicted step {d ? ms(d.predicted_step_s) : '—'} ms · Measured {d ? ms(d.measured_step_s) : '—'} ms</p>
    </section>
    <section className="atlas-card workspace-metric">
      <h2>SLO Pressure <Gauge size={18} /></h2>
      <div className="workspace-value">{d ? pct(d.slo_pressure) : '—'}</div>
      <p>KV reserved · {d?.kv_reserved_blocks ?? '—'} blocks</p>
    </section>
  </div>;
}

const paths = {
  queue: 'M222 50 C345 50 271 185 400 200',
  prediction: 'M222 150 C290 150 308 200 400 200',
  slo: 'M222 250 C290 250 308 200 400 200',
  fairness: 'M222 350 C345 350 271 215 400 200',
  candidates: 'M400 200 C529 185 455 50 578 50',
  capacity: 'M400 200 C492 200 510 150 578 150',
  latency: 'M400 200 C492 200 510 250 578 250',
  batch: 'M400 200 C529 215 455 350 578 350',
};

function DecisionEngine({ snapshot, decision: d, unavailable }: {
  snapshot?: Snapshot; decision?: SchedulingDecision; unavailable: string;
}) {
  const { status, pulses, events, eventsError } = useRuntime();
  const [paused, setPaused] = useState(false);
  const live = paused || eventsError || !status ? [] : pulses;
  const forTypes = (...types: string[]) => live.filter(e => types.includes(e.event_type));
  // The backend exposes age and boost in snapshots, without a fairness event.
  const signals = {
    queue: forTypes('REQUEST_RECEIVED', 'REQUEST_QUEUED', 'SCHEDULING_ITERATION_STARTED'),
    prediction: forTypes('OUTPUT_LENGTH_PREDICTED'),
    slo: forTypes('CONTROLLER_UPDATED').filter(e => typeof e.payload.slo_pressure === 'number'),
    fairness: [],
    candidates: forTypes('CANDIDATE_BUDGETS_EVALUATED'),
    capacity: forTypes('KV_CACHE_CAPACITY_CHECKED'),
    latency: forTypes('STEP_LATENCY_MEASURED'),
    batch: forTypes('BATCH_SELECTED', 'PREFILL_EXECUTED', 'DECODE_EXECUTED'),
  };
  const waiting = snapshot?.waiting[0];
  const prediction = events.filter(e => e.event_type === 'OUTPUT_LENGTH_PREDICTED').pop();
  const length = prediction?.payload.expected;
  const policy = snapshot?.scheduler ?? status?.scheduler;
  const nodes = [
    ['queue', ListOrdered, 'Waiting queue', snapshot ? `${snapshot.waiting.length} waiting` : 'Unavailable'],
    ['prediction', ChartNoAxesColumn, 'Output prediction', status && prediction?.req_id != null && typeof length === 'number'
      ? `Last #${prediction?.req_id} · ${Math.round(length)} tok` : 'No recent event'],
    ['slo', Target, 'SLO constraints', d ? `${pct(d.slo_pressure)} pressure` : 'Awaiting decision'],
    ['fairness', Scale, 'Age & fairness', waiting ? `#${waiting.req_id} · +${waiting.aging_boost} boost`
      : snapshot ? 'No waiting requests' : 'Unavailable'],
    ['candidates', Workflow, 'Candidate budgets', d?.candidates?.length ? `${d.candidates.length} evaluated` : 'No candidates'],
    ['capacity', MemoryStick, 'KV capacity', status ? `${status.kv_free_blocks} blocks free` : 'Unavailable'],
    ['latency', Activity, 'Latency & risk', d ? `${ms(d.predicted_step_s)} ms predicted` : 'Awaiting decision'],
    ['batch', Boxes, 'Selected batch', d ? `${d.selected_req_ids.length} selected` : 'Awaiting decision'],
  ] as const;

  return <section className="scheduler-engine" data-paused={paused}>
    <div className="decision-network">
      <div className="decision-title">
        <h2><Star size={20} />Scheduler Decision Engine</h2>
        <MotionButton paused={paused} toggle={() => setPaused(!paused)} />
      </div>
      <div className="decision-map">
        <Circuit viewBox="0 0 800 400" paths={paths} signals={signals} />
        {nodes.map(([key, Icon, name, value]) =>
          <div className="decision-node" key={key} data-active={!!signals[key].length}>
            <Icon size={18} /><div><strong>{name}</strong><span>{value}</span></div>
          </div>)}
        <div className="decision-core"><Orb /><strong>{policy === 'harp' ? 'HARP' : policy ?? '—'}</strong></div>
      </div>
      <p>{paused ? 'Motion paused · Data continues to update.' : eventsError || !status
        ? 'Event feed unavailable · No live motion.' : 'Gold pulses follow observed events.'} Paths show dependencies. Fairness uses queue snapshots.</p>
    </div>
    <aside className="atlas-card decision-inspector">
      <h3>Decision Inspector</h3>
      {d ? <>
        <div className="decision-mode">Latest #{d.iteration} <code>{d.controller_mode}</code></div>
        <p>{d.explanation || 'Controller rationale unavailable.'}</p>
        <dl>
          <div><dt>Policy</dt><dd>{d.policy}</dd></div>
          <div><dt>Token budget</dt><dd>{d.selected_budget} tokens</dd></div>
          <div><dt>KV reserved</dt><dd>{d.kv_reserved_blocks} blocks</dd></div>
          <div><dt>SLO pressure</dt><dd>{pct(d.slo_pressure)}</dd></div>
          <div><dt>Selected requests</dt><dd>{d.selected_req_ids.map(id => <code key={id}>#{id} </code>)}
            {!d.selected_req_ids.length && 'None'}</dd></div>
        </dl>
      </> : <p>{unavailable || 'Waiting for the first scheduling decision.'}</p>}
      {status && <div className="decision-targets">Current SLO targets<br />TTFT {ms(status.ttft_slo)} ms · TPOT {ms(status.tpot_slo)} ms</div>}
    </aside>
  </section>;
}

function QueueRow({ item: r, running }: { item: QueueItem; running: boolean }) {
  const [expanded, setExpanded] = useState(false);
  // The request's next stage is defined by its pending token count, including
  // tokens to recompute after a preemption. It is not a per-token event trace.
  const stage = r.pending > 1 ? 'Prefill' : r.pending === 1 ? 'Decode' : '—';
  const fields = [
    ['State', r.state], ['Task', r.task], ['Priority', r.priority], ['Prompt tokens', r.prompt_len],
    ['Predicted tokens', r.predicted_output_len], ['q10 / q50 / q90', [r.predicted_q10, r.predicted_q50, r.predicted_q90].map(v => v ?? '—').join(' / ')],
    ['Prediction rank', r.predicted_rank], [running ? 'Age' : 'Wait', r.wait_time_s + ' s'],
    ['Aging boost', r.aging_boost], ['Computed / pending', r.num_computed + ' / ' + r.pending],
    ['Generated / limit', r.num_generated + ' / ' + r.max_output_tokens], ['Remaining estimate', r.remaining_work_est],
    ['Blocks held', r.blocks_held], ['Preemptions', r.num_preemptions], ['Correlation ID', r.correlation_id],
    ['Prompt preview', r.prompt_preview],
  ];
  return <>
    <tr>
      <th scope="row"><button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        <ChevronDown size={14} />#{r.req_id}</button>
        <span>{r.state}</span>
        {r.num_preemptions > 0 && <span>{running ? 'Re-admitted' : 'Preempted'} ×{r.num_preemptions}</span>}
      </th>
      {running ? <>
        <td>{stage}</td><td>{r.num_computed} / {r.pending}</td>
        <td>{r.num_generated} / {r.max_output_tokens}</td><td>{r.blocks_held}</td>
      </> : <>
        <td>{r.task}<span>Priority {r.priority}</span></td>
        <td>{r.prompt_len}</td>
        <td>{r.predicted_output_len?.toFixed(1) ?? '—'}<span>{r.predicted_q10 == null || r.predicted_q90 == null
          ? 'Interval unavailable' : `[${r.predicted_q10.toFixed(1)}–${r.predicted_q90.toFixed(1)}]`}</span></td>
        <td>{r.wait_time_s} s<span>+{r.aging_boost}</span></td>
      </>}
      <td>{r.remaining_work_est}</td>
    </tr>
    {expanded && <tr><td colSpan={6}><dl className="queue-details">
      {fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}
    </dl></td></tr>}
  </>;
}

function Queue({ items, running = false, unavailable }: { items?: QueueItem[]; running?: boolean; unavailable: string }) {
  const name = running ? 'Running Batch' : 'Waiting Queue';
  const Icon = running ? Activity : Clock3;
  const columns = running ? ['Next stage', 'Computed / pending', 'Generated / limit', 'Blocks']
    : ['Task', 'Prompt', 'Prediction [q10–q90]', 'Wait / boost'];
  return <section className="atlas-card scheduler-queue">
    <h3><Icon size={18} />{name} <span>{items?.length ?? '—'}</span></h3>
    {items?.length ? <div className="queue-scroll" tabIndex={0} role="region" aria-label={name}>
      <table>
        <thead><tr>{['Request', ...columns, 'Remaining est.'].map(field => <th scope="col" key={field}>{field}</th>)}</tr></thead>
        <tbody>{items.map(r => <QueueRow key={r.req_id} item={r} running={running} />)}</tbody>
      </table>
    </div> : <p>{unavailable || (running ? 'No running sequences.' : 'Waiting queue is empty.')}</p>}
  </section>;
}

export function LiveSchedulerPage() {
  const { pathname } = useLocation();
  const { data, error, isFetchedAfterMount } = useQuery<Snapshot>({
    queryKey: ['scheduler-snapshot'],
    queryFn: () => apiFetch('/api/v1/scheduler/snapshot'),
    refetchInterval: 800,
    retry: false,
    networkMode: 'always',
  });

  // The inspector above the charts grows once the initial snapshot arrives.
  // Resolve the legacy deep link once, without scrolling on later refreshes.
  useEffect(() => {
    if (/^\/adaptive-batching\/?$/i.test(pathname) && isFetchedAfterMount) {
      document.getElementById('adaptive-batching')?.scrollIntoView?.({ block: 'start' });
    }
  }, [pathname, isFetchedAfterMount]);

  const snapshot = error || !isFetchedAfterMount ? undefined : data;
  const history = snapshot?.decisions ?? emptyHistory;
  const decision = history[history.length - 1];
  const unavailable = error ? 'Snapshot unavailable.' : !snapshot ? 'Loading snapshot…' : '';
  return <div className="atlas-stack">
    <WorkspaceHeader title="Adaptive Scheduler" subtitle="Live scheduling, adaptive batching and iteration-level decisions." />
    {error && <div role="alert" className="connection-error">Scheduler snapshot unavailable — {error.message}</div>}
    <SchedulerMetrics decision={decision} />
    <DecisionEngine snapshot={snapshot} decision={decision} unavailable={unavailable} />
    <section>
      <h2 className="atlas-section-title">Live Scheduling</h2>
      <p className="atlas-subtitle">{snapshot && <>Iteration #{snapshot.iteration} · </>}Expand a request to inspect its latest snapshot.</p>
      <div className="scheduler-queues">
        <Queue items={snapshot?.waiting} unavailable={unavailable} />
        <Queue items={snapshot?.running} unavailable={unavailable} running />
      </div>
    </section>
    <AdaptiveBatchingPage decisions={history} />
  </div>;
}
