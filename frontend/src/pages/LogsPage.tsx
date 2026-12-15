import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiFetch } from '../api/client';
import { PageHeader, SectionCard } from '../components/GlassUI';

export function LogsPage() {
  const [eventFilter, setEventFilter] = useState('');
  const [serviceFilter, setServiceFilter] = useState('');
  const [reqFilter, setReqFilter] = useState('');

  const params = new URLSearchParams({ limit: '250' });
  if (eventFilter) params.set('event_type', eventFilter);
  if (serviceFilter) params.set('service', serviceFilter);
  if (reqFilter) params.set('req_id', reqFilter);

  const { data } = useQuery<{ events: Array<Record<string, unknown>> }>({
    queryKey: ['logs', eventFilter, serviceFilter, reqFilter],
    queryFn: () => apiFetch(`/api/v1/logs?${params.toString()}`),
    refetchInterval: 1000,
  });

  const events = (data?.events ?? []).slice().reverse();

  return (
    <div>
      <PageHeader
        title="Live Runtime Event Logs"
        subtitle="Unified event stream shared between the terminal live monitor and the dashboard."
      />

      <SectionCard
        title="Event Filters"
        right={
          <div className="flex flex-wrap gap-2">
            <select
              value={serviceFilter}
              onChange={(e) => setServiceFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white/80 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="">All Services</option>
              <option value="gateway">gateway</option>
              <option value="worker">worker</option>
              <option value="scheduler">scheduler</option>
              <option value="executor">executor</option>
              <option value="telemetry">telemetry</option>
            </select>
            <input
              type="text"
              placeholder="Event type (e.g. BATCH_SELECTED)"
              value={eventFilter}
              onChange={(e) => setEventFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white/80 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
            />
            <input
              type="text"
              placeholder="Req ID"
              value={reqFilter}
              onChange={(e) => setReqFilter(e.target.value)}
              className="w-24 rounded-lg border border-slate-300 bg-white/80 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
            />
          </div>
        }
      >
        <div className="max-h-[560px] overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-100 dark:bg-slate-900">
              <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Service</th>
                <th className="py-2 pr-3">Event</th>
                <th className="py-2 pr-3">Req / Iter</th>
                <th className="py-2">Message</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/40 font-mono dark:divide-slate-800/40">
              {events.map((ev) => (
                <tr key={String(ev.event_id)}>
                  <td className="py-1.5 pr-3 text-slate-500">#{String(ev.event_id)}</td>
                  <td className="py-1.5 pr-3 text-slate-500">{new Date(Number(ev.timestamp) * 1000).toLocaleTimeString()}</td>
                  <td className="py-1.5 pr-3">{String(ev.service)}</td>
                  <td className="py-1.5 pr-3 text-teal-600 dark:text-teal-400">{String(ev.event_type)}</td>
                  <td className="py-1.5 pr-3 text-slate-500">
                    {ev.req_id != null ? `r=${String(ev.req_id)}` : ''} {ev.iteration != null ? `i=${String(ev.iteration)}` : ''}
                  </td>
                  <td className="py-1.5 font-sans text-slate-700 dark:text-slate-300">{String(ev.message)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
