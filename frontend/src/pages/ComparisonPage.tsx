import v3 from '../api/collegeV3.json';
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
    v3?: Record<string, DatasetEntry>;
    v2: Record<string, DatasetEntry>;
  }>({
    enabled: visible,
    queryKey: ['historical-benchmarks'],
    queryFn: () => apiFetch('/api/v1/benchmarks/historical'),
  });

  const [selectedKey, setSelectedKey] = useState<string>(v3.default);
  const college = !!error || !!data?.v3;
  const allEntries: Record<string, DatasetEntry> = college ? {
    ...(data?.v3 && Object.keys(data.v3).length ? data.v3 : v3.groups),
    'DistilBERT replay': { archived_historical: true, source_file: 'V3 · 60 held-out prompts · 1 seed', execution_mode: 'measured_trace_replay', rows: v3.semantic },
    ...Object.fromEntries(Object.keys(v3.qwen).map(model => [model, { archived_historical: true, source_file: model, execution_mode: 'HF fixed batch', rows: [] }])),
  } : { ...(data?.archived ?? {}), ...(data?.v2 ?? {}) };
  const keys = Object.keys(allEntries);
  const activeKey = allEntries[selectedKey] ? selectedKey : keys[0];
  const active = activeKey ? allEntries[activeKey] : undefined;

  if (!visible) return null;
  const qwen = (v3.qwen as Record<string, {batch:number;speed:number;peak:number}[]>)[activeKey];
  const rows = active?.rows ?? [];
  const chartRows = rows.slice(0, 25);
  const modes = [...new Set(rows.map(r => r.execution_mode || active?.execution_mode))];
  const categories = chartRows.map(r => ({
    label: `${r.scheduler || '—'}${r.rate ? `@${r.rate}` : ''}${r.label && r.label !== r.scheduler ? ` (${r.label})` : ''}`,
    context: [r.rate && `${r.rate} req/s`, modeLabel(r.execution_mode || active?.execution_mode), active?.source_file].filter(Boolean).join(' · '),
  }));

  return <div className="atlas-stack">
    <SectionHeading title="Performance Comparison" description={college ? 'RTX 4500 Ada · Recorded V3 experiments · GPT-2 scheduling and Qwen fixed-batch generation.' : 'Archived benchmark results'} />
    {error ? <p className="atlas-subtitle">Server unavailable · Showing the bundled V3 measurements.</p> : null}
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
            {key} <span>{college ? '(v3)' : allEntries[key].archived_historical ? '(archived)' : '(v2)'}</span>
          </button>)}
        </div>
        {rows.length > 25 && <p className="atlas-subtitle">Charts show the first 25 of {rows.length} rows. The table includes every row.</p>}
      </section>
      {qwen ? <>
        <div className="comparison-charts">
          <BenchmarkChart title="Throughput (tok/s)" description="Three timed repeats at each batch size" unit="tok/s"
            bars={qwen.map(x => ({label:'Batch '+x.batch,context:activeKey,value:x.speed}))}/>
          <BenchmarkChart title="Peak allocated memory (MiB)" description="Maximum across measured repeats" unit="MiB"
            bars={qwen.map(x => ({label:'Batch '+x.batch,context:activeKey,value:x.peak}))}/>
        </div>
        <section className="atlas-card ops-card atlas-stack">
          <SectionHeading title={activeKey} description="Hugging Face FP16 · 64 generated tokens per sequence · Independent of HARP scheduling."/>
          <div className="ops-scroll"><table className="ops-table metrics-table">
            <thead><tr><th>Batch</th><th>Tokens/s</th><th>Peak MiB</th></tr></thead>
            <tbody>{qwen.map(x=><tr key={x.batch}><td>{x.batch}</td><td>{x.speed}</td><td>{x.peak}</td></tr>)}</tbody>
          </table></div>
        </section>
      </> : <>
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
        <SectionHeading title={`Metrics — ${active.source_file}`}
          description={college ? (qwen ? 'Fixed batches' : activeKey === 'DistilBERT replay' ? 'One held-out replay. Host predictor time excluded.' : 'Three-seed means, including per-run P99s. Hardware calibration is exploratory.') : active.archived_historical ? 'Preserved unmodified historical CSV.' : 'Newly generated v2 experiment CSV.'}
          actions={<span className="ops-tag">{rows.length} rows</span>} />
        <div className="ops-scroll">
          <table className="ops-table metrics-table" aria-label="Raw metrics">
            <thead><tr>
              <th>Scheduler</th><th>Rate (req/s)</th><th>Throughput (tok/s)</th><th>Goodput (req/s)</th><th>SLO %</th>
              <th>TTFT P99 (s)</th><th>TPOT P99 (s)</th><th>ITL P99 (s)</th><th>Preempts</th>{activeKey==='DistilBERT replay' && <th>Predictor (ms)</th>}
            </tr></thead>
            <tbody>{rows.map((r, i) => <tr key={i}>
              <td>{r.label || r.scheduler || '—'}</td><td>{r.rate || '—'}</td><td>{metric(r.throughput_tok_s, 2)}</td>
              <td>{metric(r.goodput_req_s, 3)}</td><td>{metric(r.slo_attainment, 1, 100, '%')}</td>
              <td>{metric(r.ttft_p99, 4)}</td><td>{metric(r.tpot_p99, 4)}</td><td>{metric(r.itl_p99, 4)}</td>
              <td>{metric(r.preemptions,2)}</td>{activeKey==='DistilBERT replay' && <td>{metric(r.predictor_ms,3)}</td>}
            </tr>)}</tbody>
          </table>
        </div>
      </section>
      </>}
    </>}
  </div>;
}
