import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';

const button = (name: string) => screen.getByRole('button', { name });
const change = (field: HTMLElement, value: string) => fireEvent.change(field, { target: { value } });
const tab = (name: string) => fireEvent.click(
  within(screen.getByRole('navigation', { name: 'Benchmarking views' })).getByRole('link', { name })
);

function setup(path: string, replies: Record<string, unknown>, post?: (url: string) => Response | Promise<Response>) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const invalidate = vi.spyOn(client, 'invalidateQueries');
  const reads: string[] = [];
  const writes: [string, unknown][] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    if (init.method === 'POST') {
      writes.push([url, init.body ? JSON.parse(String(init.body)) : undefined]);
      return post?.(url) ?? Response.json({});
    }
    reads.push(url);
    const key = url.split('?')[0].replace('/api/v1/', '');
    if (key === 'status') return Response.json({ running: true, device: 'cpu', execution_mode: 'live_inference' });
    if (!(key in replies)) throw new Error('Unexpected read ' + url);
    const value = replies[key];
    return value instanceof Response ? value.clone() : Response.json(value);
  }));
  render(<QueryClientProvider client={client}>
    <MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter>
  </QueryClientProvider>);
  return { reads, writes, invalidate };
}

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const result = {
  scheduler: 'harp', rate: '4', throughput_tok_s: '12.3456', goodput_req_s: '1.3894',
  slo_attainment: '0.875', ttft_p99: '0.1437', tpot_p99: '0.0123', itl_p99: '0.00456', preemptions: 0,
};
const dataset = {
  id: 'd1', name: 'Trace', source: 'Synthetic arrivals', license: 'MIT', target_definition: 'prompt_tokens',
  provenance: 'Arrival sample', columns: ['prompt_tokens'], num_samples: 3, preview: [{ prompt_tokens: '21' }],
  distribution: { column: 'prompt_tokens', min: 21, median: 22, p90: 23, max: 23, bins: [{ range: '21–23', count: 3 }] },
};
const bench = {
  'benchmarks/jobs': { jobs: [] },
  datasets: { version: '3', datasets: [{ ...dataset, id: 'initial', name: 'Baseline' }, dataset] },
  'benchmarks/historical': {
    archived: { gpu_combined_results: { archived_historical: true, source_file: 'archive.csv', rows: Array(27).fill(result) } },
    v2: { next: { archived_historical: false, source_file: 'v2.csv', rows: [{ ...result, execution_mode: 'measured_trace_replay' }] } },
  },
};

describe('Benchmarking', () => {
  it('keeps the original presets and experiment payload, including hidden SLOs and ordered policies', async () => {
    const { writes, invalidate } = setup('/benchmarking', bench);
    const mode = screen.getByRole('combobox', { name: 'Execution Mode' });
    const run = button('Run Controlled Experiment');
    const expected = {
      name: 'HARP-Batch vs Baselines', execution_mode: 'discrete_event_simulation',
      schedulers: ['continuous', 'chunked', 'adaptive', 'harp'], rate: 4.5, num_requests: 120,
      burstiness: 1, seed: 0, num_blocks: 2048, hardware: 'A100-40GB', inference_model: 'Llama-2-7B', ttft_slo: 2, tpot_slo: 0.1,
    };
    fireEvent.click(run);
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: ['benchmark-jobs'] }));
    expect(writes).toEqual([['/api/v1/benchmarks/run', expected]]);
    for (const p of expected.schedulers) fireEvent.click(button(p));
    expect(button('harp')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(button('static'));
    change(screen.getByLabelText('Seed'), '19');
    change(mode, 'measured_trace_replay');
    fireEvent.click(button('Dark'));
    expect(writes).toHaveLength(1);
    fireEvent.click(run);
    await waitFor(() => expect(writes[1]).toEqual(['/api/v1/benchmarks/run', {
      ...expected, schedulers: ['harp', 'static'], execution_mode: 'measured_trace_replay',
      inference_model: 'tiny-random', num_requests: 24, num_blocks: 256, seed: 19,
    }]));
    change(mode, 'discrete_event_simulation');
    expect(screen.getByLabelText('KV blocks')).toHaveValue(2048);
    expect(screen.getByLabelText('Requests')).toHaveValue(120);
    expect(screen.getByLabelText('Seed')).toHaveValue(19);
  });

  it('retains each tab selection and reads original distribution bins without a submission', async () => {
    const { reads, writes } = setup('/datasets', bench);
    fireEvent.click(await screen.findByRole('button', { name: /Trace/ }));
    expect(screen.getByRole('link', { name: 'Export CSV' })).toHaveAttribute('href', '/api/v1/datasets/d1/export');
    expect(button('Inspect row 1')).toHaveTextContent('21');
    const bar = screen.getByRole('button', { name: /21–23, 3 records/ });
    fireEvent.focus(bar);
    expect(screen.getByRole('tooltip')).toHaveTextContent('prompt_tokens');
    fireEvent.keyDown(bar, { key: 'Escape' });
    expect(screen.queryByRole('tooltip')).toBeNull();
    expect(reads).not.toContain('/api/v1/benchmarks/jobs');
    tab('Controlled Benchmarking');
    change(screen.getByLabelText('Requests'), '37');
    tab('Performance Comparison');
    fireEvent.click(await screen.findByRole('button', { name: /next/ }));
    tab('Dataset Explorer');
    expect(screen.getByRole('button', { name: /Trace/ })).toHaveAttribute('aria-pressed', 'true');
    tab('Controlled Benchmarking');
    expect(screen.getByLabelText('Requests')).toHaveValue(37);
    tab('Performance Comparison');
    expect(screen.getByText('Measured Trace Replay')).toBeVisible();
    expect(writes).toEqual([]);
  });

  it('presents job progress and errors alongside results with TPOT and ITL in milliseconds', async () => {
    setup('/benchmarking', { 'benchmarks/jobs': { jobs: [
      { id: 'a', status: 'failed', execution_mode: 'discrete_event_simulation', error: 'Profile error', progress: 0.25, rows: [result] },
    ] } });
    expect(await screen.findByRole('alert')).toHaveTextContent('Profile error');
    expect(screen.getByRole('progressbar')).toHaveAttribute('value', '25');
    expect(screen.getByText('12.30')).toBeVisible();
    expect(screen.getByText('4.56')).toBeVisible();
    expect(screen.getByText('87.5%')).toBeVisible();
  });

  it('limits only charts to 25, retains historical seconds and full precision in hover details', async () => {
    setup('/comparison', bench);
    const table = within(await screen.findByRole('table', { name: 'Raw metrics' }));
    expect(table.getAllByRole('row')).toHaveLength(28);
    expect(table.getAllByText('0.0123')).toHaveLength(27);
    expect(table.getAllByText('0.0046')).toHaveLength(27);
    for (const figure of screen.getAllByRole('figure')) {
      const bars = within(figure).getAllByRole('button');
      expect(bars).toHaveLength(25);
      fireEvent.focus(bars[0]);
      const tooltip = screen.getByRole('tooltip');
      expect(tooltip).toHaveTextContent(/87.5%|12.3456 tok\/s/);
      expect(tooltip).toHaveTextContent('archive.csv');
      fireEvent.blur(bars[0]);
    }
  });
});

const recommendation = {
  id: 'r8', title: 'Reprofile', rationale: 'Drift detected', estimated_effect: 'Better estimates',
  confidence: 'medium', severity: 'warning', status: 'pending', evidence: { sample: 1 },
};
const agent = {
  summary: 'Observations', prediction_errors: { step_latency_mape: 0.293, output_len_mae: null, completed_samples: 5 },
  memory_pressure: { utilization: 0.174 }, recommendations: [recommendation], config_history: [],
};

describe('Optimization Agent', () => {
  it('guards against double approval and distinguishes an advisory from an applied change', async () => {
    let resolve!: (value: Response) => void;
    const { writes, invalidate } = setup('/agent', { agent }, () => new Promise<Response>(r => { resolve = r; }));
    expect(await screen.findByText('29.3%')).toBeVisible();
    expect(screen.getByText('KV Util 17.4%')).toBeVisible();
    expect(screen.getByText('N/A')).toBeVisible();
    fireEvent.click(button('Dark'));
    expect(writes).toEqual([]);
    fireEvent.click(button('Approve & Apply'));
    expect(await screen.findByRole('button', { name: 'Approving…' })).toBeDisabled();
    expect(button('Reject')).toBeDisabled();
    resolve(Response.json({ applied: false, approved_advisory: true }));
    expect(await screen.findByText('Advisory approved. Configuration unchanged.')).toBeVisible();
    expect(screen.getByText('No configuration changes recorded yet.')).toBeVisible();
    expect(writes).toEqual([['/api/v1/agent/recommendations/r8/approve', undefined]]);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['agent-state'] });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['status'] });
  });

  it('shows the real rollback failure and leaves rejected recommendations read-only', async () => {
    const { writes } = setup('/agent', { agent: { ...agent, recommendations: [{ ...recommendation, status: 'rejected' }] } },
      () => Response.json({ detail: 'Nothing to restore' }, { status: 400 }));
    await screen.findByText('rejected');
    expect(screen.queryByRole('button', { name: 'Approve & Apply' })).toBeNull();
    fireEvent.click(button('Rollback Last Change'));
    expect(await screen.findByRole('alert')).toHaveTextContent('Nothing to restore');
    expect(writes).toEqual([['/api/v1/agent/rollback', undefined]]);
  });
});

describe('Live logs and documentation', () => {
  it('renders newest events first, preserves zero IDs and sends filters and limit to the server', async () => {
    const event = { timestamp: 1700000000, service: 'scheduler', req_id: 0, iteration: 0, event_type: 'STEP', message: 'Finished' };
    const { reads, writes } = setup('/logs', { logs: { events: [{ ...event, event_id: 7 }, { ...event, event_id: 8 }] } });
    await screen.findByText('#8');
    expect(screen.getAllByRole('row')[1]).toHaveTextContent('#8');
    expect(screen.getAllByText('r=0 i=0')).toHaveLength(2);
    expect(screen.getAllByText(new Date(event.timestamp * 1000).toLocaleTimeString())).toHaveLength(2);
    change(screen.getByRole('combobox'), 'scheduler');
    change(screen.getByLabelText('Event type'), 'A & B');
    change(screen.getByLabelText('Request ID'), '0');
    await waitFor(() => expect(reads).toContain('/api/v1/logs?limit=250&event_type=A+%26+B&service=scheduler&req_id=0'));
    expect(writes).toEqual([]);
  });

  it('distinguishes no records from no matches and errors', async () => {
    const responses = { logs: Response.json({ events: [] }) };
    setup('/logs', responses);
    await screen.findByText('No events returned.');
    change(screen.getByLabelText('Request ID'), '123');
    await screen.findByText('No matching filtered events.');
    responses.logs = Response.json({ detail: 'Event store offline' }, { status: 503 });
    change(screen.getByLabelText('Request ID'), '456');
    expect(await screen.findByRole('alert')).toHaveTextContent('Event store offline');
    expect(screen.getByText('Refresh failed')).toBeVisible();
  });

  it('keeps research metadata, limitations, architecture points and original reference URLs', async () => {
    const paper = { name: 'Published system', venue: 'Conference', idea: 'Design', link: 'https://example.org/papers/1' };
    const { writes } = setup('/research', {
      research: { title: 'Study title', algorithm_name: 'Method name', problem_statement: 'Motivation',
        limitations: ['First constraint', 'Second constraint'], papers: [paper] },
    });
    expect(await screen.findByText('Study title')).toBeVisible();
    expect(screen.getByText('Method name')).toBeVisible();
    expect(screen.getByText('Motivation')).toBeVisible();
    expect(screen.getAllByRole('listitem').map(li => li.textContent).slice(-2)).toEqual(['First constraint', 'Second constraint']);
    for (const name of ['Version 1 Baseline', 'HARP-Batch (v2)']) {
      const section = screen.getByRole('heading', { name }).closest('section')!;
      expect(within(section).getAllByRole('listitem')).toHaveLength(4);
    }
    const link = screen.getByRole('link', { name: 'Paper' });
    expect(link).toHaveAttribute('href', paper.link);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noreferrer');
    expect(writes).toEqual([]);
  });
});

const settings = {
  scheduler_name: 'static', model_id: 'custom', backend: 'test-worker', num_blocks: 300, ttft_slo: 1, tpot_slo: 0.02,
  available_schedulers: ['static', 'harp'], available_models: ['custom', 'gpt2'], token_budget: 999,
};

describe('Platform Settings', () => {
  it('separates confirmed settings and drafts, waits for explicit application and confirms only after success', async () => {
    let resolve!: (response: Response) => void;
    const replies = { settings };
    const { writes, invalidate } = setup('/settings', replies, () => new Promise<Response>(r => { resolve = r; }));
    await screen.findByText('300');
    expect(screen.getByLabelText(/Chunked Fixed Budget/)).toHaveValue(512);
    change(screen.getByLabelText(/KV-Cache Capacity/), '401');
    change(screen.getByLabelText(/TPOT SLO/), '0.005');
    fireEvent.click(button('Dark'));
    expect(screen.getByText('300')).toBeVisible();
    expect(screen.getByText('Unsaved edits')).toBeVisible();
    expect(writes).toEqual([]);
    fireEvent.click(button('Validate & Apply Configuration'));
    expect(await screen.findByRole('button', { name: 'Applying...' })).toBeDisabled();
    expect(writes).toEqual([['/api/v1/settings', {
      scheduler_name: 'static', model_id: 'custom', num_blocks: 401, ttft_slo: 1, tpot_slo: 0.005,
      token_budget: 512, note: 'Applied from Settings page',
    }]]);
    expect(screen.queryByText(/Configuration validated/)).toBeNull();
    replies.settings = { ...settings, num_blocks: 401, tpot_slo: 0.005 };
    resolve(Response.json({}));
    await screen.findByText('401');
    expect(screen.getByText('Configuration validated and applied to live worker.')).toBeVisible();
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['settings'] });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['status'] });
    change(screen.getByLabelText(/TTFT SLO/), '1.8');
    expect(screen.queryByText(/Configuration validated/)).toBeNull();
  });

  it('keeps validation failures visible without reporting success or retrying the mutation', async () => {
    const { writes } = setup('/settings', { settings }, () => Response.json({ detail: 'Invalid SLO' }, { status: 400 }));
    await screen.findByText('300');
    fireEvent.click(button('Validate & Apply Configuration'));
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid SLO');
    expect(screen.queryByText(/Configuration validated/)).toBeNull();
    expect(writes).toHaveLength(1);
    expect(screen.getByText('300')).toBeVisible();
  });
});
