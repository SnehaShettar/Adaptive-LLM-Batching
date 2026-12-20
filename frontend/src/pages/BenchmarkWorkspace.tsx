import { NavLink, useMatch } from 'react-router-dom';
import { ChartColumn, Database, FlaskConical } from 'lucide-react';
import { WorkspaceHeader } from '../components/Workspace';
import { DatasetsPage } from './DatasetsPage';
import { BenchmarkingPage } from './BenchmarkingPage';
import { ComparisonPage } from './ComparisonPage';
import './benchmark.css';

const tabs = [
  { route: '/datasets', label: 'Dataset Explorer', icon: Database },
  { route: '/benchmarking', label: 'Controlled Benchmarking', icon: FlaskConical },
  { route: '/comparison', label: 'Performance Comparison', icon: ChartColumn },
];

export function BenchmarkWorkspace() {
  const datasets = useMatch('/datasets');
  const comparison = useMatch('/comparison');
  return <div className="atlas-stack benchmark-workspace">
    <WorkspaceHeader title="Benchmarking" subtitle="Dataset intelligence, controlled experiments and performance evaluation." />
    <nav className="benchmark-tabs" aria-label="Benchmarking views">
      {tabs.map(({ route, label, icon: Icon }) => (
        <NavLink key={route} to={route}><Icon size={17} />{label}</NavLink>
      ))}
    </nav>
    <DatasetsPage visible={!!datasets} />
    <BenchmarkingPage visible={!datasets && !comparison} />
    <ComparisonPage visible={!!comparison} />
  </div>;
}
