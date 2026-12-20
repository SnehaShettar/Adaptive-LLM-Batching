import v3 from '../api/collegeV3.json';
import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { CheckCircle2, Download } from 'lucide-react';
import { apiFetch } from '../api/client';
import { Inspector, OperationError, SectionHeading } from '../components/Operations';
import { BenchmarkChart } from './BenchmarkChart';

interface DatasetInfo {
  id: string;
  name: string;
  source: string;
  license: string;
  target_definition: string;
  provenance: string;
  num_samples?: number;
  columns?: string[];
  splits?: Record<string, number>;
  preview: Array<Record<string, string>>;
  distribution?: {
    column: string;
    min: number;
    median: number;
    p90: number;
    max: number;
    bins: Array<{ range: string; count: number }>;
  };
}

export function DatasetsPage({ visible = true }: { visible?: boolean }) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const { data, error, isPending } = useQuery<{ version: string; datasets: DatasetInfo[] }>({
    enabled: visible,
    queryKey: ['datasets'],
    queryFn: () => apiFetch('/api/v1/datasets'),
  });

  const datasets = data?.datasets ?? [];
  const active = datasets.find((d) => d.id === selectedId) ?? datasets[0];

  if (!visible) return null;
  return <div className="atlas-stack">
    <SectionHeading title="Dataset Explorer" description="Inspect versioned prompt-length, hardware-latency, and BurstGPT-style arrival trace datasets."
      actions={<span className="ops-tag" data-tone="gold">Manifest v{data?.version ?? '2.0.0'}</span>} />
    <DatasetBrief />
    <OperationError error={error} />
    {isPending && <p role="status">Loading datasets…</p>}
    {data && !active && <div className="atlas-card ops-card">
      <SectionHeading title="No Datasets Found" description="Run the dataset preparation builder or inspect datasets/manifest.json." />
      <p className="ops-empty">No dataset entries registered yet.</p>
    </div>}
    <div className="dataset-options">
      {datasets.map(dataset => <button className="atlas-card ops-card" key={dataset.id} aria-pressed={dataset === active}
        onClick={() => setSelectedId(dataset.id)}>
        <span className="ops-row"><span className="ops-tag">{dataset.num_samples ?? '—'} rows</span>
          {dataset === active && <CheckCircle2 size={19} />}
        </span>
        <strong>{dataset.name}</strong>
        <span><b>Source</b> {dataset.source}</span>
        <span><b>License</b> {dataset.license}</span>
        <span><b>Target</b> {dataset.target_definition}</span>
      </button>)}
    </div>
    {active && <DatasetDetail key={active.id} dataset={active} />}
  </div>;
}

function DatasetDetail({ dataset }: { dataset: DatasetInfo }) {
  const [row, setRow] = useState<number | null>(null);
  const dist = dataset.distribution;
  const columns = dataset.columns ?? [];
  const splits = Object.entries(dataset.splits ?? {});
  const unit = dist?.column === 'measured_step_s' ? 'seconds' : dist?.column.endsWith('_tokens') ? 'tokens' : '';
  return <>
    <section className="atlas-card ops-card atlas-stack">
      <SectionHeading title="Metadata & Splits" description={dataset.name}
        actions={<a className="ops-button primary" href={`/api/v1/datasets/${dataset.id}/export`}><Download size={16} />Export CSV</a>} />
      <dl className="dataset-metadata">
        <dt>Source</dt><dd>{dataset.source}</dd>
        <dt>License</dt><dd>{dataset.license}</dd>
        <dt>Provenance</dt><dd>{dataset.provenance || '—'}</dd>
        <dt>Samples</dt><dd className="ops-actions"><strong>{dataset.num_samples ?? '—'}</strong>
          {splits.length ? splits.map(([key, count]) => <span className="ops-tag" key={key}>{key} · {count}</span>) : 'Splits N/A'}
        </dd>
        <dt>Schema</dt><dd className="dataset-schema">{columns.join(' · ') || '—'}</dd>
      </dl>
    </section>
    {dist ? <div className="atlas-stack">
      <div className="workspace-kpis">
        {([['Minimum', dist.min], ['Median', dist.median], ['P90', dist.p90], ['Maximum', dist.max]] as const)
          .map(([label, value]) => <div className="workspace-metric atlas-card" key={label}>
            <h2>{label}</h2><div className="workspace-value">{value.toFixed(2)}<small>{unit}</small></div>
          </div>)}
      </div>
      <BenchmarkChart title={`Distribution · ${dist.column}`} description={unit ? `Bin ranges in ${unit}` : 'Bin ranges'} unit="records"
        bars={dist.bins.map(bin => ({ label: bin.range, value: bin.count, context: [dist.column, unit].filter(Boolean).join(' · ') }))} />
    </div> : <section className="atlas-card ops-card"><SectionHeading title="No distribution chart" description="No numeric distribution available." /></section>}
    <section className="atlas-card ops-card atlas-stack">
      <SectionHeading title="Dataset Preview — Top 15 Rows"
        description="Select a row to inspect the returned fields. The server may truncate preview text." />
      {dataset.preview?.length ? <div className="ops-scroll">
        <table aria-label="Dataset preview" className="ops-table preview-table">
          <thead><tr>{columns.slice(0, 8).map(col => <th key={col}>{col}</th>)}</tr></thead>
          <tbody>{dataset.preview.slice(0, 15).map((entry, i) => <tr key={i} onClick={() => setRow(i)}>
            {columns.slice(0, 8).map((column, j) => <td key={column}>
              {j === 0 ? <button aria-label={`Inspect row ${i + 1}`} onClick={() => setRow(i)}>{entry[column] ?? '—'}</button> : entry[column]}
            </td>)}
          </tr>)}</tbody>
        </table>
      </div> : <p className="ops-empty">No preview records available.</p>}
    </section>
    {row != null && dataset.preview[row] && <Inspector title={`Preview row ${row + 1}`} onClose={() => setRow(null)}>
      <dl className="dataset-metadata">{Object.entries(dataset.preview[row]).map(([key, value]) =>
        <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
    </Inspector>}
  </>;
}

const sourceNames: Record<string, string> = {
  'tatsu-lab/alpaca': 'Alpaca',
  'databricks/databricks-dolly-15k': 'Dolly 15k',
  'iamtarun/python_code_instructions_18k_alpaca': 'Python Code Instructions',
  'OpenAssistant/oasst1': 'OASST1',
};

function DatasetBrief() {
  const { counts, sources, max_len } = v3.training;
  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  const split = { Training: counts.train, Validation: counts.val, Calibration: counts.calibration, Test: counts.test };
  return <section className="atlas-card dataset-brief" aria-label="V3 predictor dataset">
    <h2>Output length prediction · V3</h2>
    <p><strong>{total.toLocaleString('en-US')} unique prompt–response pairs</strong> from <strong>{Object.keys(sources).length} datasets</strong> for DistilBERT fine-tuning and evaluation.</p>
    <p className="source-list">{Object.entries(sources).map(([id, n]) =>
      <span key={id}>{sourceNames[id] ?? id} <strong>{n.toLocaleString('en-US')}</strong></span>
    )}</p>
    <dl>{Object.entries(split).map(([label, n]) =>
      <div key={label}><dt>{label}</dt><dd>{n.toLocaleString('en-US')}</dd></div>
    )}</dl>
    <p><strong>Input</strong> · Prompt text, up to {max_len} input tokens.
      {' '}<strong>Target</strong> · Log of one plus the response token count.</p>
    <p>The calibration split sets the prediction interval. The test split measures accuracy on unseen examples.</p>
  </section>;
}
