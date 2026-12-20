import { useId } from 'react';
import { Pause, Play } from 'lucide-react';
import type { RuntimeEvent } from '../api/runtime';
import { Gold, starPath } from './Star';
import './circuit.css';

export function MotionButton({ paused, toggle }: { paused: boolean; toggle: () => void }) {
  const label = paused ? 'Resume motion' : 'Pause motion';
  const Icon = paused ? Play : Pause;
  return <button className="motion-toggle" type="button" onClick={toggle} aria-label={label} title={label}>
    <Icon size={14} />
  </button>;
}

export function requestIds(event: RuntimeEvent): number[] {
  if (event.req_id != null) return [event.req_id];
  const ids = event.payload?.selected_req_ids;
  return Array.isArray(ids) ? ids : [];
}

interface CircuitProps {
  paths: Record<string, string>;
  signals: Record<string, RuntimeEvent[]>;
  viewBox: string;
  className?: string;
}

// SVG paths and CSS motion use the same coordinates. Batch-only events get
// one signal, without inferring which requests participated in prefill/decode.
export function Circuit({ paths, signals, viewBox, className }: CircuitProps) {
  const id = useId();
  const gold = `url(#${id})`;
  return (
    <svg className={`circuit ${className ?? ''}`} aria-hidden="true" viewBox={viewBox} preserveAspectRatio="none">
      <defs><Gold id={id} /></defs>
      {Object.entries(paths).map(([name, d]) => {
        const events = signals[name] ?? [];
        // Limit concurrent DOM work on token-heavy workloads. Retain separate
        // particles for each request and coalesce rapid updates on a path.
        const traces = new Map<string, number | null>();
        for (const event of events) {
          const ids = requestIds(event);
          for (const req of ids.length ? ids : [null]) {
            const slot = Math.floor(event.timestamp * 2);
            traces.set(`${req}-${slot}`, req);
          }
        }
        return <g key={name} data-path={name} className={events.length ? 'energized' : ''}>
          <path d={d} className="circuit-line" vectorEffect="non-scaling-stroke" />
          <path d={d} className="circuit-trace" vectorEffect="non-scaling-stroke" transform="translate(0,5)" />
          {Array.from(traces).slice(-14).map(([key, req], index) =>
            <g key={key} data-request={req} className="spark"
              style={{ offsetPath: `path("${d}")`, animationDelay: `${index * 24}ms` }}>
              <path transform="translate(-8 -8) scale(.5)" d={starPath} fill={gold} stroke="#fff5cf" strokeWidth="1"/>
            </g>
          )}
        </g>;
      })}
    </svg>
  );
}
