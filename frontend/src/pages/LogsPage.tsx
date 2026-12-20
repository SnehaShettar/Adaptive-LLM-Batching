import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Filter, Terminal } from 'lucide-react';
import { apiFetch } from '../api/client';
import { Inspector, OperationError, SectionHeading } from '../components/Operations';
import './logs.css';

interface LogEvent {
  event_id: number;
  timestamp: number;
  service: string;
  event_type: string;
  req_id?: number | string | null;
  iteration?: number | null;
  message: string;
}

export function LogsPage() {
  const [eventFilter, setEventFilter] = useState('');
  const [serviceFilter, setServiceFilter] = useState('');
  const [reqFilter, setReqFilter] = useState('');

  const params = new URLSearchParams({ limit: '250' });
  if (eventFilter) params.set('event_type', eventFilter);
  if (serviceFilter) params.set('service', serviceFilter);
  if (reqFilter) params.set('req_id', reqFilter);

  const { data, error, isPending, isFetching, dataUpdatedAt } = useQuery<{ events: LogEvent[] }>({
    queryKey: ['logs', eventFilter, serviceFilter, reqFilter],
    queryFn: () => apiFetch(`/api/v1/logs?${params.toString()}`),
    refetchInterval: 1000,
  });

  const events = (data?.events ?? []).slice().reverse();

  const [selected, setSelected] = useState<LogEvent | null>(null);
  const body = useRef<HTMLTableSectionElement>(null);
  const last = useRef<{ filters: string; id: number }>();
  const filters = params.toString();
  const filtered = !!(eventFilter || serviceFilter || reqFilter);

  // The event store allocates increasing IDs. Start a new baseline after a filter change.
  useEffect(() => {
    if (!data) return;
    const previous = last.current;
    const latest = data.events[data.events.length - 1]?.event_id ?? 0;
    const sameFilters = previous?.filters === filters;
    last.current = { filters, id: sameFilters ? Math.max(previous.id, latest) : latest };
    if (!sameFilters || previous.id >= latest || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    for (const row of body.current?.rows ?? []) {
      if (Number(row.dataset.eventId) <= previous.id) break;
      row.animate?.([{ backgroundColor: '#d0ad6d38' }, { backgroundColor: 'transparent' }], { duration: 850 });
    }
  }, [data, filters]);

  const status = error ? 'Refresh failed' : isPending ? 'Loading…' : isFetching ? 'Refreshing…'
    : `Updated ${new Date(dataUpdatedAt).toLocaleTimeString()}`;

  return <div className="atlas-stack logs-page">
    <header className="page-intro">
      <div><h1>Live Runtime Event Logs</h1>
        <p>Unified event stream shared between the terminal live monitor and the dashboard.</p>
      </div>
    </header>
    <section className="atlas-card ops-card atlas-stack">
      <SectionHeading title="Event Filters" actions={<Filter size={17} />} />
      <div className="log-filters">
        <label className="ops-field">Service
          <select value={serviceFilter} onChange={e => setServiceFilter(e.target.value)}>
            <option value="">All Services</option>
            {['gateway', 'worker', 'scheduler', 'executor', 'telemetry'].map(s => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <label className="ops-field">Event type
          <input type="text" placeholder="Event type (e.g. BATCH_SELECTED)" value={eventFilter} onChange={e => setEventFilter(e.target.value)} />
        </label>
        <label className="ops-field">Request ID
          <input type="text" placeholder="Req ID" value={reqFilter} onChange={e => setReqFilter(e.target.value)} />
        </label>
      </div>
    </section>
    <OperationError error={error} />
    <section className="event-terminal atlas-card">
      <div className="ops-row">
        <h2 className="atlas-section-title"><Terminal size={20} />Runtime Event Terminal</h2>
        <span>{data && `${events.length} returned · `}{status}</span>
      </div>
      <div className="terminal-scroll" tabIndex={0} role="region" aria-label="Runtime events, newest first">
        <table>
          <thead><tr><th>ID</th><th>Time</th><th>Service</th><th>Event</th><th>Req / Iter</th><th>Message</th></tr></thead>
          <tbody ref={body}>
            {events.map(ev => <tr key={ev.event_id} data-event-id={ev.event_id} onClick={e => {
              e.currentTarget.querySelector('button')?.focus({ preventScroll: true });
              setSelected(ev);
            }}>
              <td><button aria-label={`Inspect event #${ev.event_id}`}>#{ev.event_id}</button></td>
              <td>{new Date(Number(ev.timestamp) * 1000).toLocaleTimeString()}</td>
              <td data-service={ev.service}>{ev.service}</td>
              <td>{ev.event_type}</td>
              <td>{ev.req_id != null ? `r=${ev.req_id}` : ''} {ev.iteration != null ? `i=${ev.iteration}` : ''}</td>
              <td>{ev.message}</td>
            </tr>)}
          </tbody>
        </table>
      </div>
      {!events.length && <p role="status">{isPending ? 'Loading events…' : error ? 'Events unavailable.'
        : filtered ? 'No matching filtered events.' : 'No events returned.'}</p>}
    </section>
    {selected && <Inspector title={`Event #${selected.event_id}`} onClose={() => setSelected(null)}>
      <p>{selected.message}</p>
      <pre>{JSON.stringify(selected, null, 2)}</pre>
    </Inspector>}
  </div>;
}
