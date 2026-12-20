import type { ReactNode } from 'react';
import { Box, Cpu, Layers, Radio, Workflow } from 'lucide-react';
import { useRuntime } from '../api/runtime';
import './workspace.css';

export function WorkspaceHeader({ title, subtitle, actions, modelLabel = 'Model' }: {
  title: string;
  subtitle: string;
  actions?: ReactNode;
  modelLabel?: string;
}) {
  const { status, modelUnconfirmed } = useRuntime();
  const runtime = [
    { label: 'Execution', icon: Workflow, value: status?.execution_mode?.replace(/_/g, ' ') },
    { label: 'Policy', icon: Layers, value: status?.scheduler },
    { label: modelLabel, icon: Box, value: modelUnconfirmed ? 'Load unconfirmed' : status?.model_id },
    { label: 'Device', icon: Cpu, value: status?.device?.toUpperCase() },
    { label: 'Predictor', icon: Radio, value: status?.predictor, fallback: status?.fallback_active },
  ];
  return (
    <header className="workspace-heading">
      <div className="page-intro">
        <div><h1>{title}</h1><p>{subtitle}</p></div>
        {actions}
      </div>
      <dl className="workspace-runtime atlas-card">
        {runtime.map(({ label, icon: Icon, value, fallback }) => (
          <div key={label}>
            <dt><Icon size={15} />{label}{fallback && <span>Fallback</span>}</dt>
            <dd>{value ?? '—'}</dd>
          </div>
        ))}
      </dl>
    </header>
  );
}
