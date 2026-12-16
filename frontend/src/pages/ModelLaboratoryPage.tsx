import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check, FolderInput, RotateCcw } from 'lucide-react';
import { apiFetch } from '../api/client';
import { ErrorBanner, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface RegistryEntry {
  model_id: string;
  artifact_type: 'output_length' | 'step_latency';
  model_family: string;
  version: string;
  target_inference_model: string;
  hardware_target: string;
  dataset_version: string;
  evaluation_metrics: Record<string, unknown>;
  active: boolean;
  valid: boolean;
  builtin?: boolean;
  error?: string | null;
}

export function ModelLaboratoryPage() {
  const qc = useQueryClient();
  const [importPath, setImportPath] = useState('');
  const [err, setErr] = useState<string | null>(null);

  const { data } = useQuery<{
    active_output_length: string | null;
    active_step_latency: string | null;
    fallback_output_active: boolean;
    fallback_latency_active: boolean;
    output_length: RegistryEntry[];
    step_latency: RegistryEntry[];
    baselines: RegistryEntry[];
  }>({
    queryKey: ['registry'],
    queryFn: () => apiFetch('/api/v1/registry'),
  });

  const activateMut = useMutation({
    mutationFn: (payload: { artifact_type: string; model_id: string | null }) =>
      apiFetch('/api/v1/registry/activate', { method: 'POST', body: JSON.stringify(payload) }),
    onSuccess: () => {
      setErr(null);
      qc.invalidateQueries({ queryKey: ['registry'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
    onError: (e: Error) => setErr(e.message),
  });

  const rollbackMut = useMutation({
    mutationFn: (artifact_type: string) =>
      apiFetch(`/api/v1/registry/rollback?artifact_type=${artifact_type}`, { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['registry'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
  });

  const importMut = useMutation({
    mutationFn: () =>
      apiFetch('/api/v1/registry/import', {
        method: 'POST',
        body: JSON.stringify({ path: importPath, activate: true }),
      }),
    onSuccess: () => {
      setImportPath('');
      setErr(null);
      qc.invalidateQueries({ queryKey: ['registry'] });
      qc.invalidateQueries({ queryKey: ['status'] });
    },
    onError: (e: Error) => setErr(e.message),
  });

  const allModels = [
    ...(data?.baselines ?? []),
    ...(data?.output_length ?? []),
    ...(data?.step_latency ?? []),
  ];

  return (
    <div>
      <PageHeader
        title="Model Laboratory"
        subtitle="Compare EMA/analytical baselines with imported ML/semantic predictors and residual latency artifacts."
        badge={
          <StatusPill tone={data?.fallback_output_active ? 'amber' : 'emerald'}>
            {data?.fallback_output_active ? 'Fallback: EMA + Analytical' : `Active: ${data?.active_output_length}`}
          </StatusPill>
        }
      />

      {err && <div className="mb-4"><ErrorBanner message={err} /></div>}

      <SectionCard
        title="Import Validated Model Artifact"
        description="Validates manifest.json, calibration.json, feature ordering, and blocks unsafe pickle/joblib files."
        className="mb-6"
      >
        <div className="flex flex-wrap gap-3">
          <input
            type="text"
            value={importPath}
            onChange={(e) => setImportPath(e.target.value)}
            placeholder="Path to artifact directory (e.g., models/output_length/ridge_v2)"
            className="min-w-[280px] flex-1 rounded-lg border border-slate-300 bg-white/80 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
          />
          <button
            onClick={() => importMut.mutate()}
            disabled={!importPath || importMut.isPending}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
          >
            <FolderInput className="h-4 w-4" /> Import & Activate
          </button>
          <button
            onClick={() => rollbackMut.mutate('output_length')}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-2 text-sm hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
          >
            <RotateCcw className="h-4 w-4" /> Rollback Output Model
          </button>
        </div>
      </SectionCard>

      <SectionCard title="Registered Predictors & Residual Models" description="Controlled activation and champion/challenger metrics.">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200/80 text-xs uppercase text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-4">Model ID</th>
                <th className="py-2 pr-4">Type</th>
                <th className="py-2 pr-4">Family</th>
                <th className="py-2 pr-4">Target HW / Model</th>
                <th className="py-2 pr-4">Evaluation Metrics</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/50 dark:divide-slate-800/50">
              {allModels.map((m) => (
                <tr key={`${m.artifact_type}-${m.model_id}`}>
                  <td className="py-2.5 pr-4 font-mono text-xs font-semibold">{m.model_id}</td>
                  <td className="py-2.5 pr-4 text-xs">{m.artifact_type}</td>
                  <td className="py-2.5 pr-4 text-xs">{m.model_family}</td>
                  <td className="py-2.5 pr-4 text-xs">{m.hardware_target} · {m.target_inference_model}</td>
                  <td className="py-2.5 pr-4 font-mono text-xs text-slate-500">
                    {JSON.stringify(m.evaluation_metrics)}
                  </td>
                  <td className="py-2.5 pr-4">
                    {m.active ? (
                      <StatusPill tone="emerald">Active</StatusPill>
                    ) : m.valid ? (
                      <StatusPill tone="slate">Validated</StatusPill>
                    ) : (
                      <StatusPill tone="rose">Invalid: {m.error}</StatusPill>
                    )}
                  </td>
                  <td className="py-2.5">
                    {!m.active && m.valid && (
                      <button
                        onClick={() =>
                          activateMut.mutate({
                            artifact_type: m.artifact_type,
                            model_id: m.builtin ? 'fallback' : m.model_id,
                          })
                        }
                        className="inline-flex items-center gap-1 rounded border border-teal-500/40 px-2.5 py-1 text-xs font-medium text-teal-600 hover:bg-teal-500/10 dark:text-teal-400"
                      >
                        <Check className="h-3.5 w-3.5" /> Activate
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
