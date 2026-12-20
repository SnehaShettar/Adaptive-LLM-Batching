import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { apiFetch, type StatusSnapshot } from './client';

export interface RuntimeEvent {
  event_id: number;
  timestamp: number;
  event_type: string;
  execution_mode: string;
  level: string;
  service: string;
  req_id: number | null;
  iteration: number | null;
  message: string;
  payload: Record<string, unknown>;
}

interface Feed {
  events: RuntimeEvent[];
  // Only newly observed events may trigger motion, never the initial history.
  pulses: RuntimeEvent[];
  eventsError: Error | null;
}

const byId = (a: RuntimeEvent, b: RuntimeEvent) => a.event_id - b.event_id;
const empty: Feed = { events: [], pulses: [], eventsError: null };
const Runtime = createContext<Feed & { status?: StatusSnapshot; error: Error | null; modelUnconfirmed?: boolean }>({
  ...empty, error: null,
});
export const useRuntime = () => useContext(Runtime);

function useEventFeed(enabled: boolean) {
  const [feed, setFeed] = useState(empty);
  const client = useQueryClient();

  useEffect(() => {
    if (!enabled) {
      setFeed(empty);
      return;
    }

    let stream: EventSource | undefined;
    let retry: number, flush: number | undefined, expire: number;
    let cursor: number | undefined;
    let reconnectAfter = 0;
    let pending: RuntimeEvent[] = [];
    const abort = new AbortController();

    // Retain a sample of each stage and request, even if a fast engine emits
    // thousands of decode events within one visual update.
    function receive(event: RuntimeEvent) {
      if (event.event_id <= (cursor ?? 0)) return;
      cursor = event.event_id;
      pending.push(event);
      if (flush !== undefined) return;
      flush = window.setTimeout(() => {
        flush = undefined;
        const batch = pending;
        pending = [];
        const lastTime = batch[batch.length - 1].timestamp;
        setFeed(old => {
          const recent = [...old.events, ...batch];
          const history = recent.slice(-40);
          const latestByType = new Map(recent.map(e => [e.event_type, e]));
          // A queue event can be hundreds of iterations behind the last token.
          const older = Array.from(latestByType.values()).filter(e => e.event_id < history[0].event_id);
          const sampled = new Map<string, RuntimeEvent>();
          for (const e of [...old.pulses, ...batch]) {
            if (lastTime - e.timestamp > 0.9) continue;
            const key = [e.event_type, e.req_id, Math.floor(e.timestamp * 2)].join('/');
            sampled.set(key, e);
          }
          return {
            events: [...older.sort(byId), ...history],
            pulses: Array.from(sampled.values()).sort(byId).slice(-350),
            eventsError: null,
          };
        });
        if (batch.some(e => /^REQUEST_(QUEUED|COMPLETED|CANCELLED|FAILED)$/.test(e.event_type))) {
          void client.invalidateQueries({ queryKey: ['status'] });
          void client.invalidateQueries({ queryKey: ['live-requests'] });
        }
        window.clearTimeout(expire);
        expire = window.setTimeout(() => setFeed(old => ({ ...old, pulses: [] })), 900);
      }, 75);
    }

    function disconnected(error: Error) {
      stream?.close();
      window.clearTimeout(flush);
      window.clearTimeout(expire);
      flush = undefined;
      pending = [];
      cursor = undefined;
      setFeed(old => ({ ...old, pulses: [], eventsError: error }));
      retry = window.setTimeout(connect, 1500);
    }

    // The gateway replays its last 25 events to new subscribers. Seed the
    // cursor from logs first, also used for polling during a stream outage.
    async function connect() {
      try {
        const { events } = await apiFetch<{ events: RuntimeEvent[] }>('/api/v1/logs?limit=40', {
          signal: abort.signal,
        });
        if (abort.signal.aborted) return;
        const newest = events[events.length - 1]?.event_id ?? 0;
        if (cursor === undefined || newest < cursor) {
          cursor = newest;
          setFeed({ ...empty, events });
        } else {
          events.forEach(receive);
        }
        if (typeof EventSource !== 'undefined' && Date.now() >= reconnectAfter) {
          stream = new EventSource('/api/v1/events/stream');
          stream.onmessage = event => receive(JSON.parse(event.data));
          stream.onerror = () => {
            if (abort.signal.aborted) return;
            reconnectAfter = Date.now() + 15000;
            disconnected(new Error('Event stream disconnected'));
          };
          return;
        }
      } catch (err) {
        if (abort.signal.aborted) return;
        disconnected(err as Error);
        return;
      }
      retry = window.setTimeout(connect, 1500);
    }
    void connect();
    return () => {
      abort.abort();
      stream?.close();
      window.clearTimeout(retry);
      window.clearTimeout(flush);
      window.clearTimeout(expire);
    };
  }, [enabled, client]);

  return feed;
}

export function RuntimeProvider({ monitor, children }: { monitor: boolean; children: ReactNode }) {
  const { data, error } = useQuery({
    queryKey: ['status'],
    queryFn: async () => {
      const snapshot = await apiFetch<StatusSnapshot>('/api/v1/status');
      const failed = sessionStorage.getItem('atlas_failed_model');
      if (failed && failed !== snapshot.model_id) sessionStorage.removeItem('atlas_failed_model');
      return snapshot;
    },
    refetchInterval: monitor ? 1000 : 1500,
    retry: false,
    networkMode: 'always',
  });
  const status = error ? undefined : data;
  const feed = useEventFeed(monitor && !!status);
  const modelUnconfirmed = !!status && status.model_id === sessionStorage.getItem('atlas_failed_model');
  return <Runtime.Provider value={{ ...feed, status, error, modelUnconfirmed }}>{children}</Runtime.Provider>;
}
