import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { LiveSchedulerPage } from './pages/LiveSchedulerPage';
import { KVCachePage } from './pages/KVCachePage';
import { ModelManagementPage } from './pages/ModelManagementPage';
import { BenchmarkWorkspace } from './pages/BenchmarkWorkspace';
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
        <Route path="/playground" element={<PlaygroundPage />} />
        <Route path="/scheduler" element={<LiveSchedulerPage />} />
        <Route path="/adaptive-batching" element={<LiveSchedulerPage />} />
        <Route path="/kv-cache" element={<KVCachePage />} />
        <Route path="/models" element={<ModelManagementPage />} />
        <Route path="/training" element={<ModelManagementPage />} />
        <Route path="/datasets" element={<BenchmarkWorkspace />} />
        <Route path="/benchmarking" element={<BenchmarkWorkspace />} />
        <Route path="/gpu-results" element={<Navigate to="/comparison" replace />} />
        <Route path="/comparison" element={<BenchmarkWorkspace />} />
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
