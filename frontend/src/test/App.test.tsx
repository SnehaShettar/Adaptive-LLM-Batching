import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppRoutes } from '../App';

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn((url: string) => {
      let body: unknown = {};
      if (url.includes('/api/v1/status')) {
        body = {
          execution_mode: 'live_inference',
          running: true,
          scheduler: 'harp',
          model_id: 'tiny-random',
          backend: 'custom_paged_gpt2',
          device: 'cpu',
          dtype: 'float32',
          supports_iteration_control: true,
          capabilities: {},
          predictor: 'ema-v1-fallback',
          fallback_active: true,
          iteration: 4,
          active_requests: 1,
          waiting_requests: 0,
          completed_requests: 3,
          cancelled_requests: 0,
          failed_requests: 0,
          total_generated_tokens: 48,
          output_tokens_per_s: 32.5,
          requests_per_s: 1.2,
          slo_attainment: 1.0,
          slo_goodput_req_s: 1.2,
          ttft_p99_ms: 14.2,
          tpot_p99_ms: 8.1,
          itl_p99_ms: 8.5,
          kv_used_blocks: 4,
          kv_free_blocks: 252,
          kv_total_blocks: 256,
          kv_block_size: 16,
          kv_utilization: 0.0156,
          total_preemptions: 0,
          ttft_slo: 2.0,
          tpot_slo: 0.1,
          latest_decision: null,
        };
      } else if (url.includes('/api/v1/research')) {
        body = {
          title: 'Adaptive LLM Batching',
          algorithm_name: 'HARP-Batch',
          problem_statement: 'Scheduling problem',
          papers: [],
          limitations: [],
        };
      } else {
        body = { points: [], events: [], requests: [], waiting: [], running: [], decisions: [], tables: {}, block_owners: [], models: [], datasets: [], jobs: [], archived: {}, v2: {}, baselines: [], output_length: [], step_latency: [], training_runs: [], recommendations: [], config_history: [] };
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve(body),
      });
    })
  );
});

describe('ATLAS routes', () => {
  it('renders Overview with live metrics and sidebar', async () => {
    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>
    );
    expect(await screen.findByText('Platform Overview')).toBeInTheDocument();
    expect(screen.getByText('ATLAS')).toBeInTheDocument();
    expect(screen.getByText('Live Inference Playground')).toBeInTheDocument();
    expect(screen.getByText('Adaptive Batching')).toBeInTheDocument();
  });

  it('renders Research & Architecture route', async () => {
    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/research']}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>
    );
    expect(await screen.findByRole('heading', { name: 'Research & Architecture' })).toBeInTheDocument();
  });
});
