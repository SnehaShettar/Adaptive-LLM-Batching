import { useId, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check, CircleAlert, Clock3, FolderInput, Radio, RotateCcw, Rows3 } from 'lucide-react';
import { apiFetch } from '../api/client';
import { ModelMetrics, ModelQueryError, ModelTable, TechnicalName } from '../components/ModelData';
import { Gold } from '../components/Star';

type ArtifactType = 'output_length' | 'step_latency';

interface RegistryEntry {
  model_id: string;
  artifact_type: ArtifactType;
  active: boolean;
  valid: boolean;
  builtin?: boolean;
  error?: string | null;
  path?: string;
  // An invalid entry can contain only its identifier, path and validation error.
  model_family?: string;
  version?: string;
  target_inference_model?: string;
  hardware_target?: string;
  dataset_version?: string;
  evaluation_metrics?: Record<string, unknown>;
}

interface Registry {
  active_output_length: string | null;
  active_step_latency: string | null;
  fallback_output_active: boolean;
  fallback_latency_active: boolean;
  output_length: RegistryEntry[];
  step_latency: RegistryEntry[];
  baselines: RegistryEntry[];
}

function PredictorSelection({ registry, type }: { registry: Registry; type: ArtifactType }) {
  const output = type === 'output_length';
  const Icon = output ? Rows3 : Clock3;
  const fallback = output ? registry.fallback_output_active : registry.fallback_latency_active;
  const active = output ? registry.active_output_length : registry.active_step_latency;
  const builtin = registry.baselines?.find(m => m.artifact_type === type && m.active);
  const name = fallback ? builtin?.model_id ?? (output ? 'EMA' : 'Analytical roofline') : active;
  return (
    <div className="atlas-card model-selection">
      <Icon size={21} />
      <div>
        <h2>{output ? 'Output-length predictor' : 'Step-latency predictor'}</h2>
        <TechnicalName value={name ?? 'Unavailable'} />
      </div>
      {name && <span className="model-state" data-tone={fallback ? 'fallback' : 'active'}>
        <Radio size={13} />{fallback ? 'Fallback' : 'Active'}
      </span>}
    </div>
  );
}

function RegistryStatus({ entry }: { entry: RegistryEntry }) {
  if (entry.active) return <span className="model-state" data-tone="active"><Radio size={13} />Active</span>;
  if (entry.valid) return <span className="model-state"><Check size={13} />Validated</span>;
  return <span className="model-state" data-tone="invalid"><CircleAlert size={13} />Invalid</span>;
}

export function ModelLaboratoryPage({ visible = true }: { visible?: boolean }) {
  const qc = useQueryClient();
  const gold = useId();
  const [importPath, setImportPath] = useState('');
  const [notice, setNotice] = useState<{ error: boolean; message: string } | null>(null);
  const { data, error, isPending, refetch } = useQuery<Registry>({
    queryKey: ['registry'],
    queryFn: () => apiFetch('/api/v1/registry'),
    enabled: visible,
  });

  function refresh(message: string) {
    setNotice({ error: false, message });
    void qc.invalidateQueries({ queryKey: ['registry'] });
    void qc.invalidateQueries({ queryKey: ['status'] });
  }
  function reportError(e: Error) {
    setNotice({ error: true, message: e.message });
  }

  const activateMut = useMutation({
    mutationFn: (payload: { artifact_type: ArtifactType; model_id: string }) =>
      apiFetch('/api/v1/registry/activate', { method: 'POST', body: JSON.stringify(payload) }),
    onSuccess: () => refresh('Activation completed.'),
    onError: reportError,
  });

  const rollbackMut = useMutation({
    mutationFn: (artifact_type: 'output_length') =>
      apiFetch(`/api/v1/registry/rollback?artifact_type=${artifact_type}`, { method: 'POST' }),
    onSuccess: () => refresh('Output model rollback completed.'),
    onError: reportError,
  });

  const importMut = useMutation({
    mutationFn: (path: string) =>
      apiFetch('/api/v1/registry/import', {
        method: 'POST',
        body: JSON.stringify({ path, activate: true }),
      }),
    onSuccess: () => {
      setImportPath('');
      refresh('Artifact imported and activated.');
    },
    onError: reportError,
  });

  if (!visible) return null;
  const busy = importMut.isPending || activateMut.isPending || rollbackMut.isPending;
  const allModels = [
    ...(data?.baselines ?? []),
    ...(data?.output_length ?? []),
    ...(data?.step_latency ?? []),
  ];

  return (
    <div className="atlas-stack model-lab">
      {error && <ModelQueryError subject="Model registry" error={error} retry={() => void refetch()} />}
      {data && <section className="model-selections" aria-label="Registry selections">
        <PredictorSelection registry={data} type="output_length" />
        <PredictorSelection registry={data} type="step_latency" />
      </section>}
      <section className="atlas-card model-import">
        <h2 className="atlas-section-title">Import Validated Model Artifact</h2>
        <p className="atlas-subtitle">Validates manifest.json, calibration.json, feature ordering, and blocks unsafe pickle/joblib files.</p>
        <div className="model-actions">
          <input type="text" aria-label="Artifact directory" value={importPath} spellCheck={false}
            onChange={e => setImportPath(e.target.value)} placeholder="models/output_length/ridge_v2"
            readOnly={importMut.isPending} />
          <button type="button" className="model-submit" onClick={() => importMut.mutate(importPath)}
            disabled={!importPath || busy} aria-busy={importMut.isPending}>
            <FolderInput size={17} stroke={`url(#${gold})`}><defs><Gold id={gold} /></defs></FolderInput>
            {importMut.isPending ? 'Importing…' : 'Import & Activate'}
          </button>
          <button type="button" onClick={() => rollbackMut.mutate('output_length')}
            disabled={busy} aria-busy={rollbackMut.isPending}>
            <RotateCcw size={16} />{rollbackMut.isPending ? 'Rolling back…' : 'Rollback Output Model'}
          </button>
        </div>
        {!busy && notice && <p role={notice.error ? 'alert' : 'status'} className="model-notice">{notice.message}</p>}
      </section>

      <ModelTable className="registry-table" title="Registered Predictors & Residual Models"
        subtitle="Controlled activation and champion/challenger metrics."
        columns={['Model ID', 'Type', 'Family', 'Target HW / Model', 'Evaluation Metrics', 'Status', 'Action']}
        count={allModels.length}
        empty={isPending ? 'Loading model registry…' : error ? 'Registry unavailable.' : 'No registered models.'}>
        {allModels.map(m => {
          const id = m.builtin ? 'fallback' : m.model_id;
          const activating = activateMut.isPending && activateMut.variables.artifact_type === m.artifact_type &&
            activateMut.variables.model_id === id;
          return (
            <tr key={`${m.artifact_type}-${m.path ?? m.model_id}`} data-active={m.active}>
              <th scope="row" aria-label={m.error ? `${m.model_id} — ${m.error}` : m.model_id}>
                <TechnicalName value={m.model_id} />
                {m.error && <span className="registry-error">{m.error}</span>}
              </th>
              <td>{m.artifact_type}</td>
              <td>{m.model_family ?? '—'}</td>
              <td>{m.hardware_target ?? '—'}{m.target_inference_model && <span>{m.target_inference_model}</span>}</td>
              <td><ModelMetrics name={m.model_id} metrics={m.evaluation_metrics} metadata={{
                Version: m.version, Dataset: m.dataset_version, Directory: m.path,
              }} /></td>
              <td><RegistryStatus entry={m} /></td>
              <td>
                {!m.active && m.valid && (
                  <button type="button" className="model-activate" disabled={busy} aria-busy={activating}
                    aria-label={`Activate ${m.model_id}`}
                    onClick={() => activateMut.mutate({ artifact_type: m.artifact_type, model_id: id })}>
                    {activating ? 'Activating…' : 'Activate'}
                  </button>
                )}
              </td>
            </tr>
          );
        })}
      </ModelTable>
    </div>
  );
}
