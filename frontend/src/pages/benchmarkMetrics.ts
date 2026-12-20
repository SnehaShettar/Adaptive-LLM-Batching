export const modeLabel = (mode?: string) => {
  if (mode === 'discrete_event_simulation') return 'Discrete-Event Simulation';
  if (mode === 'measured_trace_replay') return 'Measured Trace Replay';
  return mode || 'Mode unavailable';
};

export function numeric(value: unknown): number | null {
  if (value == null || String(value).trim() === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function metric(value: unknown, decimals: number, factor = 1, unit = '') {
  const n = numeric(value);
  return n == null ? '—' : (n * factor).toFixed(decimals) + unit;
}
