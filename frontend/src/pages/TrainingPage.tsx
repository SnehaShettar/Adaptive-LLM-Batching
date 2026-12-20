import v3 from '../api/collegeV3.json';
import { useId, useLayoutEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { BookOpen, History } from 'lucide-react';
import { apiFetch } from '../api/client';
import { ModelMetrics, ModelQueryError, ModelTable, TechnicalName } from '../components/ModelData';

interface TrainingRun {
  run_id: string;
  artifact_type: string;
  model_family: string;
  dataset_version: string;
  hardware_target: string;
  evaluation_metrics?: Record<string, unknown>;
  history_rows?: Array<Record<string, string>>;
  provenance?: string;
}

const testColumns = {
  model: 'Model', mae: 'MAE', medae: 'MedAE', rmse: 'RMSE', spearman: 'Spearman',
  kendall: 'Kendall', cov_80: '80% Coverage', width: 'Width', overhead_ms: 'Overhead (ms)',
};

function comparisonData(runs: TrainingRun[]) {
  if (runs.some(r=>r.run_id===v3.run)) return {
    source:'college', rows:v3.training.history.map(r=>({name:'Epoch '+r.epoch,mae:r.val_mae.toFixed(2)}))
  };
  const history = runs.find(r => r.run_id === 'val_comparison_all_models')?.history_rows;
  if (history?.length) {
    return {
      source: 'validation',
      rows: history.map(r => ({
        name: r.model,
        // Preserve CSV precision for labels. Empty cells are not zero-error predictions.
        mae: String(r.mae ?? '').trim() && Number.isFinite(Number(r.mae)) ? String(r.mae) : null,
      })),
    };
  }
  return {
    source: 'artifacts',
    rows: runs.flatMap(r => {
      const mae = r.evaluation_metrics?.mae;
      return typeof mae === 'number' && Number.isFinite(mae)
        ? [{ name: r.run_id, mae: String(mae) }] : [];
    }),
  };
}

// A row includes the category label, value and bar in one focusable target.
// Horizontal bars leave room for full model names, including on touch screens.
function ComparisonChart({ runs, unavailable }: { runs: TrainingRun[]; unavailable: string }) {
  const { rows, source } = comparisonData(runs);
  const [selected, select] = useState<number | null>(null);
  const tooltip = useId();
  const tip = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const node = tip.current;
    if (!node) return;
    const row = node.parentElement!;
    const position = () => {
      node.toggleAttribute('data-below', row.getBoundingClientRect().top < node.offsetHeight + 8);
    };
    position();
    window.addEventListener('scroll', position, true);
    window.addEventListener('resize', position);
    return () => {
      window.removeEventListener('scroll', position, true);
      window.removeEventListener('resize', position);
    };
  }, [selected]);
  const maximum = rows.reduce((max, row) => Math.max(max, Number(row.mae)), 0);
  // Four equal intervals starting at zero. Round only the scale, never the samples.
  const unit = 10 ** Math.floor(Math.log10(maximum / 4 || 1));
  const step = Math.ceil(maximum / (4 * unit) || 1) * unit;
  const history = source === 'validation';
  return (
    <section className="model-chart" aria-labelledby="model-chart-heading">
      <h2 id="model-chart-heading">{source==='college' ? 'DistilBERT validation by epoch' : history ? `${rows.length}-Model Output-Length Validation Comparison (Kaggle T4)`
        : rows.length ? 'Output-Length Comparison' : 'Output-Length Validation Comparison'}</h2>
      <p>Mean absolute error in tokens · Lower is better</p>
      {history && <p>Recorded Kaggle Tesla T4 validation · Four public datasets</p>}
      {source==='college' && <p>RTX 4500 Ada · Best epoch {v3.training.best_epoch} · {v3.training.counts.val} validation samples</p>}
      {source==='artifacts' && rows.length > 0 && <p>Artifact metrics shown because the validation history is unavailable.</p>}
      {rows.length ? (
        <div className="model-plot">
          <div className="model-axis" aria-hidden="true">
            <span>Model</span>
            <div>{[0, 1, 2, 3, 4].map(i => <span key={i} style={{ left: `${25 * i}%` }}>
              {Number((i * step).toPrecision(6))}
            </span>)}</div>
            <span>MAE</span>
          </div>
          {rows.map(({ name, mae }, i) => {
            const active = selected === i;
            const label = name || 'Identifier unavailable';
            const value = mae == null ? 'Unavailable' : `${mae} tokens`;
            return (
              <button type="button" className="model-bar" key={i} data-highlight={active}
                aria-label={`${label}, MAE ${value}`} aria-describedby={active ? tooltip : undefined}
                onPointerEnter={() => select(i)} onPointerLeave={e => { if (e.pointerType !== 'touch') select(null); }}
                onFocus={() => select(i)} onClick={() => select(i)}
                onBlur={() => select(null)} onKeyDown={e => { if (e.key === 'Escape') select(null); }}>
                <span>{label}</span>
                <span className="model-track">
                  {mae != null && <span style={{ width: `${100 * Number(mae) / (4 * step)}%` }} />}
                </span>
                <strong>{mae ?? '—'}</strong>
                {active && <span role="tooltip" ref={tip} id={tooltip} className="model-tooltip">
                  <b>{label}</b><span>MAE <strong>{value}</strong></span>
                </span>}
              </button>
            );
          })}
        </div>
      ) : <p className="model-chart-empty" role="status">{unavailable || 'No training comparison metrics loaded yet.'}</p>}
    </section>
  );
}

function TrainingNotebooks({college}:{college:boolean}) {
  const t=v3.training;
  if (college) return <section className="atlas-card model-notebooks">
    <h2 className="atlas-section-title">Training &amp; Evaluation</h2>
    <p className="atlas-subtitle">RTX 4500 Ada · {Object.values(t.counts).reduce((a,b)=>a+b,0).toLocaleString('en-US')} examples across four datasets</p>
    <article><h3><BookOpen size={17}/>Output-Length Prediction</h3>
      <TechnicalName value={t.base}/><p>{t.counts.train} training · {t.counts.val} validation · {t.counts.calibration} calibration · {t.counts.test} test</p>
      <p>Input limit {t.max_len} tokens · Learning rate {t.learning_rate} · Target {t.target}</p></article>
    <article><h3><BookOpen size={17}/>Hardware Calibration</h3>
      <TechnicalName value="results/v3/offline.json"/>
      <p>Saved step MAPE · Median {v3.offline.errors.all.constant_mape_pct.toFixed(2)}% · Lookup {v3.offline.errors.all.lookup_mape_pct.toFixed(2)}%. Fresh GPU validation pending.</p></article>
  </section>;
  return (
    <section className="atlas-card model-notebooks">
      <h2 className="atlas-section-title">Training Pipelines &amp; Notebooks</h2>
      <p className="atlas-subtitle">Reproducible Kaggle &amp; Colab GPU workflows exporting safe NPZ + safetensors + calibration artifacts.</p>
      <article>
        <h3><BookOpen size={17} />Output-Length Prediction</h3>
        <TechnicalName value="notebooks/01_Output_Length_Prediction_Kaggle.ipynb" />
        <p>Trained on Dolly-15k, OpenAssistant OASST1, Stanford Alpaca, and Python Code Instructions 18k with
          leak-free hash-grouped splits, comparing EMA, medians, Ridge, TF-IDF + Ridge, Random Forest,
          XGBoost, LightGBM, CatBoost, Frozen MiniLM, Fine-Tuned MiniLM, and Fine-Tuned DistilBERT multi-head encoders.</p>
      </article>
      <article>
        <h3><BookOpen size={17} />Hardware Latency Prediction</h3>
        <TechnicalName value="notebooks/02_Hardware_Latency_Prediction.ipynb" />
        <p>Historical Colab GPU calibration measured Tesla T4 CUDA step latencies. The notebook reports a
          reduction in MAPE from <strong>74.28%</strong> (analytical roofline) to <strong>10.10%</strong> (residual Ridge).</p>
      </article>
    </section>
  );
}

export function TrainingPage() {
  const { data, error, isPending, refetch } = useQuery<{ runs: TrainingRun[] }>({
    queryKey: ['training-runs'],
    queryFn: () => apiFetch('/api/v1/training/runs'),
  });
  const t=v3.training;
  const archived:TrainingRun={run_id:v3.run,artifact_type:'output_length',model_family:t.base,dataset_version:'V3 · four sources',hardware_target:'RTX 4500 Ada',evaluation_metrics:{mae:t.test_mae,rmse:t.test_rmse,spearman:t.test_spearman,coverage_80:t.coverage_80},provenance:'V3 held-out test'};
  const current=data?.runs?.find(r=>r.run_id===v3.run);
  const college=!!current || !!error;
  const runs=college ? [current ?? archived] : (data?.runs ?? []);
  const testComparison = runs.find(r => r.run_id === 'test_comparison_final')?.history_rows ?? [];
  const unavailable = isPending ? 'Loading training records…' : error ? 'Training records unavailable.' : '';
  return (
    <div className="atlas-stack model-training">
      {error && <ModelQueryError subject="Training records" error={error} retry={() => void refetch()} />}
      <div className="model-analysis">
        <ComparisonChart runs={runs} unavailable={unavailable} />
        <TrainingNotebooks college={college} />
      </div>
      {college ? <ModelTable className="model-held-out" title="Held-Out Test · RTX 4500 Ada"
        subtitle="DistilBERT regression · Prediction errors in tokens · Recorded checkpoint" count={1}
        columns={['Model','Test size','MAE','RMSE','Spearman','80% coverage']}>
        <tr><th scope="row">{t.base}</th><td>{t.counts.test}</td><td>{t.test_mae.toFixed(2)}</td>
          <td>{t.test_rmse.toFixed(2)}</td><td>{t.test_spearman.toFixed(4)}</td><td>{(100*t.coverage_80).toFixed(2)}%</td></tr>
      </ModelTable> : testComparison.length ? (
        <ModelTable className="model-held-out" title="Held-Out Multi-Dataset Test Evaluation (Kaggle Tesla T4)"
          subtitle="Evaluated once on the unseen prompt-hash test split after conformal quantile calibration."
          columns={Object.values(testColumns)} count={testComparison.length}>
          {testComparison.map((row, index) => (
            <tr key={index}>
              <th scope="row">{row.model || '—'}</th>
              {Object.keys(testColumns).slice(1).map(key => <td key={key}>{row[key] || '—'}</td>)}
            </tr>
          ))}
        </ModelTable>
      ) : !unavailable && <p className="model-missing"><History size={16} />No held-out test results available.</p>}
      <ModelTable className="model-runs" title="Recorded Training & Artifact Runs"
        subtitle="Recorded measurements. Checkpoint activation is managed separately."
        count={runs.length} empty={unavailable || 'No recorded training or artifact runs.'}
        columns={['Run / Artifact ID', 'Type', 'Family', 'Dataset', 'Hardware', 'Metrics']}>
        {runs.map((r, i) => (
          <tr key={`${r.run_id}-${i}`}>
            <th scope="row" aria-label={r.run_id}><TechnicalName value={r.run_id} /></th>
            <td><TechnicalName value={r.artifact_type ?? '—'} /></td>
            <td>{r.model_family ?? '—'}</td>
            <td><TechnicalName value={r.dataset_version ?? '—'} /></td>
            <td>{r.hardware_target ?? '—'}</td>
            <td><ModelMetrics name={r.run_id} metrics={r.evaluation_metrics} metadata={{ Source: r.provenance }} /></td>
          </tr>
        ))}
      </ModelTable>
    </div>
  );
}
