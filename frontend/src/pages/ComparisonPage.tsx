import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiFetch } from '../api/client';
import { OperationError, SectionHeading } from '../components/Operations';
import { BenchmarkChart } from './BenchmarkChart';
import { metric, modeLabel, numeric } from './benchmarkMetrics';

interface DatasetEntry {
  archived_historical: boolean;
  source_file: string;
  execution_mode?: string;
  rows: Array<Record<string, string>>;
}

export function ComparisonPage({ visible = true }: { visible?: boolean }) {
  const { data, error, isPending } = useQuery<{
    archived: Record<string, DatasetEntry>;
    v2: Record<string, DatasetEntry>;
  }>({
    enabled: visible,
    queryKey: ['historical-benchmarks'],
    queryFn: () => apiFetch('/api/v1/benchmarks/historical'),
  });

  const [selectedKey, setSelectedKey] = useState<string>('gpu_combined_results');

  const allEntries: Record<string, DatasetEntry> = {
    ...(data?.archived ?? {}),
    ...(data?.v2 ?? {}),
  };
  const keys = Object.keys(allEntries);
  const activeKey = allEntries[selectedKey] ? selectedKey : keys[0];
  const active = activeKey ? allEntries[activeKey] : undefined;

  if (!visible) return null;
  const rows = active?.rows ?? [];
  const chartRows = rows.slice(0, 25);
  const modes = [...new Set(rows.map(r => r.execution_mode || active?.execution_mode))];
  const categories = chartRows.map(r => ({
    label: `${r.scheduler || '—'}${r.rate ? `@${r.rate}` : ''}${r.label && r.label !== r.scheduler ? ` (${r.label})` : ''}`,
    context: [r.rate && `${r.rate} req/s`, modeLabel(r.execution_mode || active?.execution_mode), active?.source_file].filter(Boolean).join(' · '),
  }));

  return <div className="atlas-stack">
    <SectionHeading title="Performance Comparison" description="Inspect archived v1 benchmark results and v2 HARP-Batch experiment records." />
    <OperationError error={error} />
    {isPending && <p role="status">Loading benchmark sources…</p>}
    {data && !active && <p className="atlas-card ops-empty">No benchmark sources available.</p>}
    {active && <>
      <section className="atlas-card ops-card atlas-stack">
        <SectionHeading title="Result source" actions={<div className="ops-actions">
          {(modes.length ? modes : [active.execution_mode]).map(mode =>
            <span key={mode || 'unknown'} className="ops-tag" data-tone={mode === 'measured_trace_replay' ? 'violet' : 'gold'}>{modeLabel(mode)}</span>)}
        </div>} />
        <div className="ops-actions source-buttons">
          {keys.map(key => <button className="ops-button" key={key} aria-pressed={activeKey === key} onClick={() => setSelectedKey(key)}>
            {key} <span>{allEntries[key].archived_historical ? '(archived)' : '(v2)'}</span>
          </button>)}
        </div>
        {rows.length > 25 && <p className="atlas-subtitle">Charts show the first 25 of {rows.length} rows. The table includes every row.</p>}
      </section>
      <div className="comparison-charts" key={activeKey}>
        <BenchmarkChart title="SLO Attainment (%)" description={`Source: ${active.source_file}`} unit="%"
          bars={categories.map((item, index) => {
            const ratio = numeric(chartRows[index].slo_attainment);
            return { ...item, value: ratio == null ? null : ratio * 100 };
          })} />
        <BenchmarkChart title="Throughput (tok/s)" description="Output tokens generated per second across runs." unit="tok/s"
          bars={categories.map((item, index) => ({ ...item, value: numeric(chartRows[index].throughput_tok_s) }))} />
      </div>
      <section className="atlas-card ops-card atlas-stack">
        <SectionHeading title={`Raw Metrics Table — ${active.source_file}`}
          description={active.archived_historical ? 'Preserved unmodified historical CSV.' : 'Newly generated v2 experiment CSV.'}
          actions={<span className="ops-tag">{rows.length} rows</span>} />
        <div className="ops-scroll">
          <table className="ops-table metrics-table" aria-label="Raw metrics">
            <thead><tr>
              <th>Scheduler</th><th>Rate (req/s)</th><th>Throughput (tok/s)</th><th>Goodput (req/s)</th><th>SLO %</th>
              <th>TTFT P99 (s)</th><th>TPOT P99 (s)</th><th>ITL P99 (s)</th><th>Preempts</th>
            </tr></thead>
            <tbody>{rows.map((r, i) => <tr key={i}>
              <td>{r.label || r.scheduler || '—'}</td><td>{r.rate || '—'}</td><td>{metric(r.throughput_tok_s, 2)}</td>
              <td>{metric(r.goodput_req_s, 3)}</td><td>{metric(r.slo_attainment, 1, 100, '%')}</td>
              <td>{metric(r.ttft_p99, 4)}</td><td>{metric(r.tpot_p99, 4)}</td><td>{metric(r.itl_p99, 4)}</td>
              <td>{r.preemptions ?? '—'}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </section>
    </>}
  </div>;
}
