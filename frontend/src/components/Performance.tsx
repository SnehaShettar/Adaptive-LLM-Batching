import { memo } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Activity, ArrowUpRight, ChartNoAxesCombined, RadioTower } from 'lucide-react';
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiFetch } from '../api/client';
import { useRuntime } from '../api/runtime';
import { Star } from './Star';
import './performance.css';

interface Step {
  iteration: number;
  measured_ms: number;
  predicted_ms: number;
  budget: number | null;
  kv_util: number;
}

async function loadSteps() {
  const { points } = await apiFetch<{ points: Step[] }>('/api/v1/telemetry/timeseries?limit=120');
  // Telemetry stores zero until the controller reports its first positive budget.
  return points.map(step => step.budget === 0 ? { ...step, budget: null } : step);
}

const gold = '#E4C07C';
const sage = '#A7D1BB';
const axis = { tick: { fontSize: 11, fill: '#C7D5C8' }, axisLine: false, tickLine: false, tickMargin: 8 };

function StepChart({ steps, latency, message }: { steps: Step[]; latency?: boolean; message: string }) {
  const title = latency ? 'Predicted vs Measured Step Latency' : 'Dynamic Token Budget & KV Pressure';
  const budgets = steps.filter(step => step.budget != null).length;
  const EmptyIcon = latency ? Activity : ChartNoAxesCombined;

  return (
    <section className="performance-panel">
      <h2>{title}</h2>
      <div className="performance-legend">
        <span>{latency ? 'Measured (ms)' : steps.length && !budgets ? 'Budget unavailable' : 'Last budget (tokens)'}</span>
        <span className={latency ? 'predicted' : 'pressure'}>{latency ? 'Predicted (ms)' : 'KV pressure (%)'}</span>
      </div>
      {message ? (
        <div className="performance-empty">
          <EmptyIcon size={24} aria-hidden="true" />
          {message}
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={202}>
          <ComposedChart data={steps} accessibilityLayer title={title} margin={{ top: 10, right: 8, bottom: 8 }}>
            <CartesianGrid stroke="#82978A" strokeOpacity={0.28} strokeDasharray="3 5" vertical={false} />
            <XAxis
              {...axis}
              dataKey="iteration"
              minTickGap={16}
              height={44}
              label={{ value: 'Iteration', position: 'insideBottom', offset: -4, fill: '#C7D5C8', fontSize: 11 }}
            />
            <YAxis {...axis} width={46} hide={!latency && !budgets} allowDecimals={latency === true} />
            {!latency && <YAxis {...axis} yAxisId="kv" orientation="right" width={44} unit="%" />}
            <Tooltip
              isAnimationActive={false}
              labelFormatter={iteration => `Iteration ${iteration}`}
              cursor={{ stroke: '#C7D5C8', strokeDasharray: '4 4' }}
              contentStyle={{ background: '#091518', color: '#F1E8D5', border: '1px solid #526A5E', borderRadius: 8, fontSize: 12 }}
            />
            {latency ? (
              <Line type="linear" dataKey="predicted_ms" name="Predicted" unit=" ms" stroke={sage}
                strokeDasharray="6 4" strokeWidth={2} dot={steps.length === 1} isAnimationActive={false} />
            ) : (
              <Area yAxisId="kv" type="linear" dataKey="kv_util" name="KV pressure" unit="%"
                stroke={sage} strokeWidth={2} fill="#9CBDA2" fillOpacity={0.2} dot={steps.length === 1} isAnimationActive={false} />
            )}
            {latency ? (
              <Line type="linear" dataKey="measured_ms" name="Measured" unit=" ms"
                stroke={gold} strokeWidth={2} dot={steps.length === 1} isAnimationActive={false} />
            ) : (
              <Line type="stepAfter" dataKey="budget" name="Budget" unit=" tokens"
                stroke={gold} strokeWidth={2} dot={budgets === 1} isAnimationActive={false} />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      )}
    </section>
  );
}

// Isolate the charts from high-frequency token events in the activity feed.
const StepCharts = memo(function StepCharts({ connection }: { connection: string }) {
  const { data: steps = [], error, isPending } = useQuery({
    queryKey: ['timeseries'],
    queryFn: loadSteps,
    refetchInterval: 1500,
  });
  const message = connection || (error ? `Telemetry unavailable. ${error.message}` :
    isPending ? 'Loading telemetry…' : !steps.length ? 'No scheduling iterations recorded yet.' : '');

  return (
    <div className="performance-charts">
      <StepChart latency steps={steps} message={message} />
      <StepChart steps={steps} message={message} />
    </div>
  );
});

const time = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium', hourCycle: 'h23' });

export function Performance() {
  const { events, pulses, status, error, eventsError } = useRuntime();
  const connection = error ? 'Disconnected from the inference service.' : !status ? 'Connecting to the inference service…' : '';
  const message = connection || (eventsError ? `Activity unavailable. ${eventsError.message}` : '');

  return (
    <>
      <StepCharts connection={connection} />
      <section className="performance-panel">
        <div className="activity-heading">
          <h2>Recent Scheduling Activity</h2>
          <Link to="/logs">Live Logs <ArrowUpRight size={15} aria-hidden="true" /></Link>
        </div>
        {message || !events.length ? (
          <div className="performance-empty">
            <RadioTower size={22} aria-hidden="true" />
            {message || 'No scheduling events recorded yet.'}
          </div>
        ) : (
          <ol className="activity-list" tabIndex={0} aria-label="Recent scheduling events, newest first">
            {events.slice(-15).reverse().map(event => {
              const when = new Date(event.timestamp * 1000);
              const selected = event.payload?.selected_req_ids;
              const ids = event.req_id != null ? [event.req_id] : Array.isArray(selected) ? selected : [];
              return (
                <li
                  key={`${event.event_id}-${event.timestamp}`}
                  className={pulses.includes(event) ? 'activity-arrival' : undefined}
                >
                  <time dateTime={when.toISOString()} title={when.toLocaleString()}>{time.format(when)}</time>
                  <div className="activity-name">
                    <Star size={14} />
                    <code>{event.event_type}</code>
                  </div>
                  <div className="activity-ids">
                    {ids.map(id => <code key={id}>REQ-{id}</code>)}
                    {event.iteration != null && <span>Iter {event.iteration}</span>}
                  </div>
                  <div className="activity-message">
                    <span>#{event.event_id} · {event.service}</span>
                    {event.message}
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </section>
    </>
  );
}
