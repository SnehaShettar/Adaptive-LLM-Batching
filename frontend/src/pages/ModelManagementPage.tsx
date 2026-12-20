import { NavLink, useMatch } from 'react-router-dom';
import { BookOpen, FlaskConical } from 'lucide-react';
import { WorkspaceHeader } from '../components/Workspace';
import { ModelLaboratoryPage } from './ModelLaboratoryPage';
import { TrainingPage } from './TrainingPage';
import './models.css';

export function ModelManagementPage() {
  const training = !!useMatch('/training');
  return (
    <div className="atlas-stack model-workspace">
      <WorkspaceHeader title="Model Management" modelLabel="Inference model"
        subtitle="Manage validated model artifacts, prediction models, training records and evaluation results." />
      <nav className="model-tabs" aria-label="Model Management">
        <NavLink to="/models" end><FlaskConical size={17} />Model Laboratory</NavLink>
        <NavLink to="/training" end><BookOpen size={17} />Training &amp; Fine-Tuning</NavLink>
      </nav>
      {/* Keep the path and any pending operation across tabs. Only query the visible module. */}
      <ModelLaboratoryPage visible={!training} />
      {training && <TrainingPage />}
    </div>
  );
}
