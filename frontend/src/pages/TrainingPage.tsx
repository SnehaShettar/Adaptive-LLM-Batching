import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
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
  const valComparison = runs.find((r) => r.run_id === 'val_comparison_all_models')?.history_rows ?? [];
  const testComparison = runs.find((r) => r.run_id === 'test_comparison_final')?.history_rows ?? [];

  const valChart = valComparison.map((r) => ({
    name: r.model,
    mae: Number(r.mae ?? 0),
    spearman: Number(((Number(r.spearman ?? 0)) * 100).toFixed(1)),
  }));

  const artifactChart = runs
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
        subtitle="Kaggle model comparison and the RTX 4500 Ada DistilBERT experiment. Checkpoints remain opt-in."
        badge={<StatusPill tone="indigo">4 public datasets · T4 and RTX 4500 Ada</StatusPill>}
      />

      <a className="mb-5 block font-semibold underline" href="/atlas-v3.html#semantic">RTX 4500 Ada · DistilBERT test metrics and scheduling cost</a>
      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="12-Model Output-Length Validation Comparison (Kaggle T4)"
          description="MAE (tokens, lower is better) across Dolly-15k + OASST1 + Alpaca + Code Instructions."
        >
          <div className="h-72 w-full">
            {(valChart.length > 0 ? valChart : artifactChart).length === 0 ? (
              <div className="flex h-full items-center justify-center text-base text-slate-500">
                No training comparison metrics loaded yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={valChart.length > 0 ? valChart : artifactChart}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.25} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} angle={-22} textAnchor="end" height={72} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="mae" name="MAE (tokens)" fill="#0d9488" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        <SectionCard
          title="Training Pipelines & Notebooks"
          description="Reproducible Kaggle & Colab GPU workflows exporting safe NPZ + safetensors + calibration artifacts."
        >
          <div className="space-y-3 text-sm">
            <div className="glass-subtle p-3.5">
              <div className="font-mono text-sm font-bold text-teal-700">
                notebooks/01_Output_Length_Prediction_Kaggle.ipynb
              </div>
              <p className="mt-1 text-sm text-slate-700">
                Trained on Dolly-15k, OpenAssistant oasst1, Stanford Alpaca, and Python Code Instructions 18k with leak-free
                hash-grouped splits, comparing EMA, medians, Ridge, TF-IDF+Ridge, RF, XGBoost, LightGBM, CatBoost,
                Frozen MiniLM, Fine-Tuned MiniLM, and Fine-Tuned DistilBERT multi-head encoders.
              </p>
            </div>
            <div className="glass-subtle p-3.5">
              <div className="font-mono text-sm font-bold text-sky-700">
                notebooks/02_Hardware_Latency_Prediction.ipynb
              </div>
              <p className="mt-1 text-sm text-slate-700">
                Instrumented real Tesla T4 CUDA step latencies and reduced MAPE from 74.28% (analytical roofline) down to 10.10% (residual Ridge).
              </p>
            </div>
          </div>
        </SectionCard>
      </div>

      {testComparison.length > 0 && (
        <SectionCard
          title="Held-Out Multi-Dataset Test Evaluation (Kaggle Tesla T4)"
          description="Evaluated once on unseen prompt-hash test split after conformal quantile calibration."
          className="mb-6"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-300/80 uppercase text-slate-600">
                  <th className="py-2.5 pr-4">Model</th>
                  <th className="py-2.5 pr-4">MAE</th>
                  <th className="py-2.5 pr-4">MedAE</th>
                  <th className="py-2.5 pr-4">RMSE</th>
                  <th className="py-2.5 pr-4">Spearman</th>
                  <th className="py-2.5 pr-4">Kendall</th>
                  <th className="py-2.5 pr-4">80% Coverage</th>
                  <th className="py-2.5 pr-4">Width</th>
                  <th className="py-2.5">Overhead (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70">
                {testComparison.map((row) => (
                  <tr key={row.model}>
                    <td className="py-2.5 pr-4 font-semibold text-slate-900">{row.model}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.mae}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.medae}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.rmse}</td>
                    <td className="py-2.5 pr-4 font-mono font-semibold text-teal-700">{row.spearman}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.kendall}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.cov_80}</td>
                    <td className="py-2.5 pr-4 font-mono">{row.width}</td>
                    <td className="py-2.5 font-mono">{row.overhead_ms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}

      <SectionCard title="Recorded Training & Artifact Runs" description="Validated artifacts and comparison runs registered in ATLAS.">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-300/80 uppercase text-slate-600">
                <th className="py-2.5 pr-4">Run / Artifact ID</th>
                <th className="py-2.5 pr-4">Type</th>
                <th className="py-2.5 pr-4">Family</th>
                <th className="py-2.5 pr-4">Dataset</th>
                <th className="py-2.5 pr-4">Hardware</th>
                <th className="py-2.5">Metrics</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70">
              {runs.map((r) => (
                <tr key={r.run_id}>
                  <td className="py-2.5 pr-4 font-mono font-semibold text-slate-900">{r.run_id}</td>
                  <td className="py-2.5 pr-4">{r.artifact_type}</td>
                  <td className="py-2.5 pr-4">{r.model_family}</td>
                  <td className="py-2.5 pr-4 font-mono">{r.dataset_version}</td>
                  <td className="py-2.5 pr-4">{r.hardware_target}</td>
                  <td className="py-2.5 font-mono text-xs">{JSON.stringify(r.evaluation_metrics)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
