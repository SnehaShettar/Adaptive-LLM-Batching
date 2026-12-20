import { useState } from 'react';
import { Binary, Cpu, Inbox, Network, TextCursorInput, Waves } from 'lucide-react';
import type { ReqSummary } from '../pages/PlaygroundPage';
import { useRuntime, type RuntimeEvent } from '../api/runtime';
import { Circuit, MotionButton, requestIds } from './Circuit';
import { Orb } from './Orb';
import './execution.css';

const paths = {
  incoming: 'M100 130 C210 130 210 130 320 130',
  prefill: 'M320 130 C438 130 403 59 528 59 S632 130 720 130',
  decode: 'M320 130 C438 130 403 201 528 201 S632 130 720 130',
  response: 'M720 130 H900',
};
const smallPaths = {
  incoming: 'M160 45 V166',
  prefill: 'M160 166 C160 247 81 210 81 310 S160 358 160 426',
  decode: 'M160 166 C160 247 239 210 239 310 S160 358 160 426',
  response: 'M160 426 V530',
};

function stageFor(event: RuntimeEvent) {
  switch (event.event_type) {
    case 'REQUEST_RECEIVED':
    case 'REQUEST_QUEUED': return 'incoming';
    case 'BATCH_SELECTED':
    case 'KV_CACHE_CAPACITY_CHECKED':
    case 'SCHEDULING_ITERATION_STARTED': return 'scheduler';
    case 'PREFILL_EXECUTED': return 'prefill';
    case 'DECODE_EXECUTED': return 'decode';
    case 'TOKEN_GENERATED':
    case 'REQUEST_COMPLETED': return 'response';
  }
}

function requestState(r: ReqSummary) {
  if (r.error || r.timed_out || r.stop_reason === 'timeout') return 'failed';
  if (r.cancelled || r.stop_reason === 'cancelled') return 'cancelled';
  return r.state === 'running' && r.num_generated > 0 ? 'streaming' : r.state;
}

export function LiveExecution({ requests }: { requests: ReqSummary[] }) {
  const { pulses, events, status, error, eventsError } = useRuntime();
  const [paused, setPaused] = useState(false);
  const signals: Record<string, RuntimeEvent[]> = {};
  if (status && !eventsError) {
    for (const event of pulses) {
      const stage = stageFor(event);
      if (stage) (signals[stage] ??= []).push(event);
    }
  }

  const active = requests.filter(r => ['waiting', 'running'].includes(r.state));
  const decision = status?.latest_decision;
  // The stream can advance many steps between status polls. Show allocation
  // only for a batch with a corresponding measured step.
  const measured = [...events].reverse().find(e => e.event_type === 'STEP_LATENCY_MEASURED');
  const completed = events.find(e => e.event_type === 'BATCH_SELECTED' && e.iteration === measured?.iteration);
  const last = completed && (completed.iteration ?? 0) > (decision?.iteration ?? 0)
    ? { iteration: completed.iteration, prefill_tokens: completed.payload.prefill_tokens,
        decode_tokens: completed.payload.decode_tokens, selected_req_ids: requestIds(completed) }
    : decision;
  const recent = [...events].reverse();
  const recentBatch = recent.find(e => e.event_type === 'BATCH_SELECTED');
  // Gateway rejections can arrive before a request has an ID or history row.
  const terminal = recent.find(e => ['REQUEST_COMPLETED', 'REQUEST_FAILED', 'REQUEST_CANCELLED'].includes(e.event_type));
  const current = recentBatch && (recentBatch.iteration ?? 0) >= (last?.iteration ?? 0);
  const ids = current ? requestIds(recentBatch) : last?.selected_req_ids;
  const iteration = current ? recentBatch.iteration : last?.iteration;
  const state = error ? 'Disconnected' : !status ? 'Connecting' : eventsError ? 'Feed offline' : !status.running ? 'Stopped'
    : active.some(r => requestState(r) === 'streaming') ? 'Streaming'
    : status.active_requests || active.some(r => r.state === 'running') ? 'Running'
    : status.waiting_requests || active.length ? 'Waiting'
    : terminal?.event_type === 'REQUEST_FAILED' ? 'Failed'
    : terminal?.event_type === 'REQUEST_CANCELLED' ? 'Cancelled'
    : terminal?.event_type === 'REQUEST_COMPLETED' ? 'Finished'
    : requests.length ? requestState(requests[0]) : 'Idle';

  const stages = [
    { name: 'incoming', title: 'Incoming requests', icon: Inbox, value: status && `${status.waiting_requests} waiting` },
    { name: 'prefill', title: 'Prefill', icon: TextCursorInput, value: last && `${last.prefill_tokens} tokens` },
    { name: 'decode', title: 'Decode', icon: Binary, value: last && `${last.decode_tokens} tokens` },
    { name: 'executor', title: 'Executor', icon: Cpu, value: status?.device.toUpperCase() },
    { name: 'response', title: 'Response output', icon: Waves, value: status && `${status.completed_requests} finished` },
  ];
  return (
    <section className="atlas-card execution" data-paused={paused}>
      <header>
        <div>
          <h2 className="atlas-section-title"><Network size={20} /> Live Request Execution</h2>
          <p className="atlas-subtitle">Adaptive scheduling and token generation.</p>
        </div>
        <span className="execution-state">{state}</span>
        <MotionButton paused={paused} toggle={() => setPaused(!paused)} />
      </header>
      <div className="exec-map">
        <Circuit paths={paths} signals={signals} viewBox="0 0 1000 260" className="circuit-wide" />
        <Circuit paths={smallPaths} signals={signals} viewBox="0 0 320 580" className="circuit-narrow" />
        <div className="exec-engine" data-active={!!signals.scheduler}>
          <Orb /><span>HARP Engine</span>
        </div>
        {stages.map(({ name, title, icon: Icon, value }) =>
          <div key={name} className={`exec-node exec-${name}`}
            data-active={!!signals[name] || (name === 'executor' && !!(signals.prefill || signals.decode))}>
            <Icon size={19} />{title}
            <small>{value ?? '—'}</small>
          </div>
        )}
      </div>
      <div className="exec-readout">
        {error || eventsError ? 'Execution telemetry unavailable' : <>
          <span>Last step {last ? `#${last.iteration}` : '—'}</span>
          <span>Selected batch {iteration != null ? `#${iteration}` : '—'} {ids?.map(id => <code key={id}>#{id}</code>)}</span>
          {requests.length > 0 && <div>
            {(active.length ? active : requests.slice(0, 4)).map(r =>
              <span key={r.correlation_id}><code>#{r.req_id}</code> {requestState(r)}</span>
            )}
          </div>}
        </>}
      </div>
    </section>
  );
}
