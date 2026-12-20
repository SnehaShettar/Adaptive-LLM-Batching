import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { LiveSchedulerPage } from './pages/LiveSchedulerPage';
import { AdaptiveBatchingPage } from './pages/AdaptiveBatchingPage';
import { KVCachePage } from './pages/KVCachePage';
import { ModelLaboratoryPage } from './pages/ModelLaboratoryPage';
import { TrainingPage } from './pages/TrainingPage';
import { DatasetsPage } from './pages/DatasetsPage';
import { BenchmarkingPage } from './pages/BenchmarkingPage';
import { ComparisonPage } from './pages/ComparisonPage';
import { HardwareProfilerPage } from './pages/HardwareProfilerPage';
import { AgentPage } from './pages/AgentPage';
import { ResearchPage } from './pages/ResearchPage';
import { LogsPage } from './pages/LogsPage';
import { SettingsPage } from './pages/SettingsPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 400,
    },
  },
});

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/gpu-results" element={<iframe title="RTX 4500 Ada experiments" src="/atlas-v3.html" className="w-full rounded-xl border-0" style={{height:'82vh'}} />} />
        <Route path="/playground" element={<PlaygroundPage />} />
        <Route path="/scheduler" element={<LiveSchedulerPage />} />
        <Route path="/adaptive-batching" element={<AdaptiveBatchingPage />} />
        <Route path="/kv-cache" element={<KVCachePage />} />
        <Route path="/models" element={<ModelLaboratoryPage />} />
        <Route path="/training" element={<TrainingPage />} />
        <Route path="/datasets" element={<DatasetsPage />} />
        <Route path="/benchmarking" element={<BenchmarkingPage />} />
        <Route path="/comparison" element={<ComparisonPage />} />
        <Route path="/profiler" element={<HardwareProfilerPage />} />
        <Route path="/agent" element={<AgentPage />} />
        <Route path="/research" element={<ResearchPage />} />
        <Route path="/logs" element={<LogsPage />} />
        <Route path="/settings" element={<SettingsPage />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
