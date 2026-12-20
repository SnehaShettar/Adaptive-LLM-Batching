import { useState } from 'react';
import { Activity, Box, Cpu, Gauge, Layers3, ListOrdered, Network, Radio, Waves } from 'lucide-react';
import { useRuntime, type RuntimeEvent } from '../api/runtime';
import type { StatusSnapshot } from '../api/client';
import { Circuit, MotionButton } from './Circuit';
import { Orb } from './Orb';
import { Star } from './Star';
import './topology.css';

const systems = {
  engine: { title: 'Adaptive LLM Scheduler', description: 'Selects the next batch and token budget using the active scheduling policy.' },
  queue: { title: 'Request Queue', description: 'Holds incoming prompts for priority evaluation and admission to a batch.' },
  hardware: { title: 'Hardware & GPU', description: 'Tracks logical KV blocks on the execution device. Device utilization is unavailable.' },
  batch: { title: 'Adaptive Batch Engine', description: 'Allocates prefill and decode tokens to the selected requests each iteration.' },
  performance: { title: 'Performance Monitoring', description: 'Tracks measured step time, throughput and service-level objectives.' },
  response: { title: 'Response Stream', description: 'Delivers generated tokens and tracks request completion, cancellation and failure.' },
};
type System = keyof typeof systems;

function systemFor(event: RuntimeEvent): System {
  switch (event.event_type) {
    case 'REQUEST_RECEIVED':
    case 'PROMPT_TOKENIZED':
    case 'OUTPUT_LENGTH_PREDICTED':
    case 'REQUEST_QUEUED': return 'queue';
    case 'KV_CACHE_CAPACITY_CHECKED':
    case 'PREEMPTION_TRIGGERED': return 'hardware';
    case 'BATCH_SELECTED':
    case 'PREFILL_EXECUTED':
    case 'DECODE_EXECUTED': return 'batch';
    case 'STEP_LATENCY_MEASURED': return 'performance';
    case 'TOKEN_GENERATED':
    case 'REQUEST_COMPLETED': return 'response';
    case 'REQUEST_CANCELLED':
    case 'REQUEST_FAILED': return 'engine';
    default: return 'engine';
  }
}

const paths = {
  queue: 'M221 88 C305 88 264 145 385 145',
  hardware: 'M385 145 C273 145 315 252 221 252',
  batch: 'M385 145 C508 145 480 58 577 58',
  performance: 'M385 145 C526 145 502 170 577 170',
  response: 'M385 145 C544 145 468 282 577 282',
};
const nodes = [
  { name: 'queue', icon: ListOrdered, label: 'Request Queue', x: 125, y: 88 },
  { name: 'hardware', icon: Cpu, label: 'Hardware & GPU', x: 125, y: 252 },
  { name: 'batch', icon: Layers3, label: 'Adaptive Batch', x: 673, y: 58 },
  { name: 'performance', icon: Gauge, label: 'Performance', x: 673, y: 170 },
  { name: 'response', icon: Waves, label: 'Response Stream', x: 673, y: 282 },
] as const;

function readings(s?: StatusSnapshot) {
  const d = s?.latest_decision;
  return {
    engine: { 'Scheduling policy': s?.scheduler.toUpperCase(), 'Iteration': s?.iteration, 'Token budget': d?.selected_budget },
    queue: { 'Waiting requests': s?.waiting_requests, 'Running': s?.active_requests, 'Completed': s?.completed_requests },
    hardware: { 'Execution device': s?.device.toUpperCase(), 'Free blocks': s?.kv_free_blocks, 'Reserved': d?.kv_reserved_blocks },
    batch: { 'Last batch size': d?.selected_req_ids.length, 'Prefill tokens': d?.prefill_tokens, 'Decode tokens': d?.decode_tokens },
    performance: {
      'P99 TTFT': s?.ttft_p99_ms ? `${s.ttft_p99_ms} ms` : null,
      'P99 TPOT': s?.tpot_p99_ms ? `${s.tpot_p99_ms} ms` : null,
      'SLO attained': s?.completed_requests ? `${(s.slo_attainment * 100).toFixed(1)}%` : null,
    },
    response: { 'Tokens generated': s?.total_generated_tokens, 'Failed': s?.failed_requests, 'Cancelled': s?.cancelled_requests },
  };
}

function Inspector({ selected, follow, onFollow }: { selected: System; follow: boolean; onFollow: () => void }) {
  const { status, events, error, eventsError } = useRuntime();
  const latest = [...events].reverse().find(e => systemFor(e) === selected);
  const decision = status?.latest_decision;
  const info = systems[selected];
  const metrics = readings(status)[selected];
  return <aside className="inspector" aria-label="Subsystem inspector">
    <div className="inspector-heading">
      <span><Star size={17} /> Inspector</span>
      <button aria-pressed={follow} onClick={onFollow} title="Follow new events automatically">
        <Radio size={14} /> Live follow
      </button>
    </div>
    <h3>{info.title}</h3>
    <p>{info.description}</p>
    <dl>
      {Object.entries(metrics).map(([label, value]) =>
        <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>
      )}
    </dl>
    <div className="inspector-log">
      <h4>Last decision</h4>
      <p>{decision ? decision.explanation || `Iteration ${decision.iteration} · ${decision.selected_budget} tokens`
        : status ? 'No scheduling decisions yet' : 'Unavailable'}</p>
      <h4>Latest event</h4>
      {error || eventsError ? 'Telemetry unavailable' : latest ?
        <details key={latest.event_type}>
          <summary><code>{latest.event_type}</code></summary>
          <p>{latest.message}</p>
        </details> : 'No recent events'}
    </div>
  </aside>;
}

export function Topology() {
  const { status: s, error, eventsError, pulses, modelUnconfirmed } = useRuntime();
  const [pinned, setPinned] = useState<System | null>(null);
  const [paused, setPaused] = useState(false);
  const signals: Record<string, RuntimeEvent[]> = {};
  if (s && !eventsError) {
    for (const event of pulses) (signals[systemFor(event)] ??= []).push(event);
  }
  const last = [...pulses].reverse().find(e => e.event_type !== 'CONTROLLER_UPDATED' && e.event_type !== 'STEP_LATENCY_MEASURED');
  const outcome = last?.event_type === 'REQUEST_FAILED' ? 'Failed' :
    last?.event_type === 'REQUEST_CANCELLED' ? 'Cancelled' :
    last?.event_type === 'REQUEST_COMPLETED' ? 'Finished' : undefined;
  const selected = pinned ?? (last && s && !eventsError ? systemFor(last) : 'engine');
  const state = error ? 'Disconnected' : !s ? 'Connecting' : eventsError ? 'Feed offline' : !s.running ? 'Stopped' :
    s.active_requests ? 'Running' : s.waiting_requests ? 'Waiting' :
    outcome ? (last?.req_id != null ? `${outcome} #${last.req_id}` : outcome) : 'Idle';
  const values = {
    queue: s && `${s.waiting_requests} waiting`,
    hardware: s?.device.toUpperCase(),
    batch: s?.latest_decision ? `${s.latest_decision.selected_req_ids.length} in last batch` : 'No batches',
    performance: s && `${s.output_tokens_per_s} tok/s`,
    response: s && `${s.completed_requests} completed`,
  };
  return <section className="atlas-card topology" data-paused={paused}>
    <div className="topology-main">
      <header className="topology-header">
        <h2 className="atlas-section-title"><Network size={19}/>Inference Topology</h2>
        <span className="topology-state"><Activity size={14}/>{state}</span>
        <MotionButton paused={paused} toggle={() => setPaused(!paused)} />
      </header>
      <div className="topology-map">
        <Circuit paths={paths} signals={signals} viewBox="0 0 800 340" />
        {nodes.map(({ name, icon: Icon, label, x, y }) => (
          <button key={name} type="button" aria-label={`Inspect ${systems[name].title}`}
            className={`subsystem sys-${name}`} style={{ left: `${x / 8}%`, top: `${y / 3.4}%` }}
            aria-pressed={selected === name} data-active={!!signals[name]} onClick={() => setPinned(name)}>
            <Icon size={21} strokeWidth={1.6} />
            <span>{label}<small>{s ? values[name] : '—'}</small></span>
          </button>
        ))}
        <button type="button" className="engine" aria-label="Inspect Adaptive LLM Scheduler"
          aria-pressed={selected === 'engine'} data-active={!!signals.engine} onClick={() => setPinned('engine')}>
          <Orb />
          <span>Adaptive LLM Scheduler<small>HARP Engine</small></span>
        </button>
      </div>
      <footer className="topology-footer">
        <span><Box size={14} /> {modelUnconfirmed ? 'Model load unconfirmed' : s?.model_id ?? 'Model unavailable'}</span>
        <span><Cpu size={14} /> {s ? `${s.device.toUpperCase()} · ${s.dtype}` : 'Device unavailable'}</span>
        <span>KV blocks <b>{s ? `${s.kv_used_blocks} / ${s.kv_total_blocks}` : '—'}</b></span>
      </footer>
    </div>
    <Inspector selected={selected} follow={!pinned} onFollow={() => setPinned(pinned ? null : selected)} />
  </section>;
}
