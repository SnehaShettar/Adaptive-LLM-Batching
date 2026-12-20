import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LiveSchedulerPage } from '../pages/LiveSchedulerPage';

const request = {
  req_id: 8, state: 'running', task: 'chat', correlation_id: 'job-8', priority: 3,
  prompt_len: 96, num_computed: 96, num_generated: 1, pending: 1, max_output_tokens: 80,
  predicted_output_len: 49, predicted_q10: 14, predicted_q50: 48, predicted_q90: 66,
  predicted_rank: 0.13, wait_time_s: 0.4, aging_boost: 0.8, remaining_work_est: 48,
  blocks_held: 6, num_preemptions: 1, prompt_preview: 'Running example',
};
const snapshot = {
  iteration: 5, scheduler: 'harp',
  running: [request],
  waiting: [{ ...request, req_id: 10, state: 'waiting', predicted_q10: null, predicted_q90: null }],
  decisions: [{
    iteration: 5, policy: 'harp', controller_mode: 'kv_protect', candidates: [],
    prefill_tokens: 96, decode_tokens: 1, selected_req_ids: [8, 9], rejected_req_ids: [10],
    preempted_req_ids: [], selected_budget: 128, kv_reserved_blocks: 7, slo_pressure: 0.1,
    predicted_compute_s: 0.00001, predicted_memory_s: 0.0001,
    predicted_step_s: 0.002, measured_step_s: 0.0034, roofline_knee_tokens: 41,
  }],
};

function mount(url = '/scheduler') {
  const client = new QueryClient();
  render(<QueryClientProvider client={client}>
    <MemoryRouter initialEntries={[url]}><LiveSchedulerPage /></MemoryRouter>
  </QueryClientProvider>);
  return client;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Unified scheduler', () => {
  it('distinguishes prefill items from tokens and keeps inspecting current rows while motion is paused', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Response.json(snapshot)));
    const client = mount();
    expect(await screen.findByText('1P + 1D')).toBeInTheDocument();
    expect(screen.getByText('Tokens · 96 prefill · 1 decode')).toBeInTheDocument();
    expect(screen.getByText('Predicted step 2 ms · Measured 3.4 ms')).toBeInTheDocument();
    const running = within(screen.getByRole('region', { name: 'Running Batch' }));
    expect(running.getByText('Decode')).toBeInTheDocument();
    expect(running.getByText('Re-admitted ×1')).toBeInTheDocument();
    fireEvent.click(running.getByRole('button', { name: '#8' }));
    expect(running.getByText('Running example')).toBeInTheDocument();
    expect(screen.getByText('Interval unavailable')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Pause motion' }));
    expect(fetch).toHaveBeenCalledTimes(1);
    client.setQueryData(['scheduler-snapshot'], { ...snapshot, running: [], waiting: [] });
    expect(await screen.findByText('No running sequences.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Resume motion' })).toBeEnabled();
  });

  it('resolves the original batching URL after the snapshot arrives', async () => {
    const scroll = vi.fn();
    vi.stubGlobal('fetch', vi.fn(async () => Response.json(snapshot)));
    mount('/adaptive-batching');
    const target = document.getElementById('adaptive-batching')!;
    target.scrollIntoView = scroll;
    await screen.findByText('1P + 1D');
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledWith('/api/v1/scheduler/snapshot', expect.any(Object));
  });

  it('does not describe unavailable data as an idle queue', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('Gateway offline', { status: 503 })));
    mount();
    expect(await screen.findByRole('alert')).toHaveTextContent('Gateway offline');
    expect(screen.queryByText('Waiting queue is empty.')).toBeNull();
    expect(screen.queryByText('No running sequences.')).toBeNull();
  });
});
