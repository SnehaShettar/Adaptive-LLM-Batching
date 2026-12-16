import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiFetch } from '../api/client';
import { PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface TrainingRun {
  run_id: string;
  artifact_type: string;
  model_family: string;
  dataset_version: string;
  hardware_target: string;
  evaluation_metrics: Record<string, number>;
  history_rows?: Array<Record<string, string>>;
  provenance?: string;
}

export function TrainingPage() {
  const { data } = useQuery<{ runs: TrainingRun[] }>({
    queryKey: ['training-runs'],
    queryFn: () => apiFetch('/api/v1/training/runs'),
  });

  const runs = data?.runs ?? [];

  const comparisonChart = runs
    .filter((r) => r.evaluation_metrics && typeof r.evaluation_metrics.mae === 'number')
    .map((r) => ({
      name: r.run_id,
      mae: r.evaluation_metrics.mae,
      spearman: r.evaluation_metrics.spearman ?? 0,
    }));

  return (
    <div>
      <PageHeader
        title="Training & Fine-Tuning"
        subtitle="Inspect real training runs, validation metrics, calibration spreads, and Colab-imported artifacts."
        badge={<StatusPill tone="indigo">Notebooks: 01_Output_Length · 02_Hardware_Latency</StatusPill>}
      />

      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Training Pipelines & Notebooks"
          description="Reproducible Colab / local training workflows exporting safe NPZ + JSON + calibration artifacts."
        >
          <div className="space-y-3 text-sm">
            <div className="glass-subtle p-3">
              <div className="font-mono text-xs font-semibold text-teal-600 dark:text-teal-400">
                notebooks/01_Output_Length_Prediction.ipynb
              </div>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Grouped prompt-hash splits, EMA/Median baselines, Ridge, TF-IDF+Ridge, Random Forest, XGBoost/CatBoost,
                MiniLM/DistilBERT multi-head encoder (log1p regression + monotonic quantiles + pairwise margin ranking), and conformal calibration.
              </p>
            </div>
            <div className="glass-subtle p-3">
              <div className="font-mono text-xs font-semibold text-sky-600 dark:text-sky-400">
                notebooks/02_Hardware_Latency_Prediction.ipynb
              </div>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Real PyTorch step profiling, analytical roofline baseline, log-ratio residual Ridge/MLP/GBDT training,
                quantile bounds, and cross-hardware transfer learning (analytical-only vs head-only vs full retrain).
              </p>
            </div>
          </div>
        </SectionCard>

        <SectionCard title="Validation MAE Comparison" description="Recorded validation metrics from imported/local training runs.">
          <div className="h-56 w-full">
            {comparisonChart.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                No training run metrics imported yet. Run a notebook or train script and import the artifact.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonChart}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="mae" name="Validation MAE" fill="#0d9488" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Recorded Training & Artifact Runs" description="Only actual executed training runs and imported artifact metrics are shown.">
        {runs.length === 0 ? (
          <p className="py-8 text-center text-sm text-slate-500">
            No training runs recorded yet. Execute notebooks/01_Output_Length_Prediction.ipynb or 02_Hardware_Latency_Prediction.ipynb.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200/80 uppercase text-slate-500 dark:border-slate-800">
                  <th className="py-2 pr-3">Run / Artifact ID</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Family</th>
                  <th className="py-2 pr-3">Dataset</th>
                  <th className="py-2 pr-3">Hardware</th>
                  <th className="py-2">Metrics</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/40 dark:divide-slate-800/40">
                {runs.map((r) => (
                  <tr key={r.run_id}>
                    <td className="py-2 pr-3 font-mono font-semibold">{r.run_id}</td>
                    <td className="py-2 pr-3">{r.artifact_type}</td>
                    <td className="py-2 pr-3">{r.model_family}</td>
                    <td className="py-2 pr-3 font-mono">{r.dataset_version}</td>
                    <td className="py-2 pr-3">{r.hardware_target}</td>
                    <td className="py-2 font-mono">{JSON.stringify(r.evaluation_metrics)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
