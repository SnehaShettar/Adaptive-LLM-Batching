import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';

const output = {
  artifact_type: 'output_length', model_id: 'output-1', active: true, valid: true,
  model_family: 'ridge', evaluation_metrics: { mae: 13.205, interval_coverage: 0.807, extra: { cohort: 9 } },
};
const latency = { artifact_type: 'step_latency', model_id: 'latency-1', active: true, valid: true };
const registry = {
  active_output_length: output.model_id, active_step_latency: latency.model_id,
  fallback_output_active: false, fallback_latency_active: false,
  baselines: [
    { ...output, model_id: 'ema', builtin: true, active: false, evaluation_metrics: { note: 'Online EMA' } },
    { ...latency, model_id: 'roofline', builtin: true, active: false },
  ],
  output_length: [
    output,
    { ...output, model_id: 'other', active: false },
    { model_id: 'invalid', artifact_type: 'output_length', active: false, valid: false, error: 'Calibration missing' },
  ],
  step_latency: [latency],
};
const status = {
  execution_mode: 'live_inference', scheduler: 'fcfs', model_id: 'inference-1',
  predictor: 'output-1@1.2', fallback_active: false, device: 'cpu', running: true,
};
const json = (body: unknown, code = 200) => Response.json(body, { status: code });
const byButton = (name: string) => screen.getByRole('button', { name });
const tab = (name: string) => within(screen.getByRole('navigation', { name: 'Model Management' }))
  .getByRole('link', { name });

function setup(path = '/models', options: {
  models?: unknown;
  runs?: unknown[];
  post?: () => Response | Promise<Response>;
  failure?: string;
} = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const invalidate = vi.spyOn(client, 'invalidateQueries');
  const reads: string[] = [];
  const writes: Array<[string, unknown]> = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    if (init.method === 'POST') {
      writes.push([url, init.body ? JSON.parse(String(init.body)) : undefined]);
      return options.post?.() ?? json({});
    }
    reads.push(url);
    if (url === '/api/v1/status') return json(status);
    if (options.failure) return json({ detail: options.failure }, 503);
    if (url === '/api/v1/registry') return json(options.models ?? registry);
    if (url === '/api/v1/training/runs') return json({ runs: options.runs ?? [] });
    throw new Error('Unexpected GET ' + url);
  }));
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter>
    </QueryClientProvider>
  );
  return { reads, writes, invalidate };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

describe('Model Laboratory', () => {
  it('keeps all registry groups, independent active types, raw metrics and invalid entries', async () => {
    const { writes } = setup();
    const table = within(await screen.findByRole('table', { name: /Registered Predictors/ }));
    expect(table.getAllByRole('row')).toHaveLength(7);
    expect(table.getAllByRole('columnheader')).toHaveLength(7);
    expect(table.getAllByText('Active')).toHaveLength(2);
    expect(table.getByText('Online EMA')).toBeVisible();
    expect(table.getByText('Calibration missing')).toBeVisible();
    expect(table.getAllByRole('button', { name: /^Activate / })).toHaveLength(3);
    expect(screen.queryByRole('button', { name: 'Activate invalid' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Activate latency-1' })).toBeNull();
    expect(screen.getByText('inference-1')).toBeVisible();
    const info = table.getByRole('row', { name: /output-1/ });
    expect(JSON.parse(info.querySelector('pre')!.textContent!)).toEqual(output.evaluation_metrics);
    expect(writes).toEqual([]);
  });

  it('preserves the exact path, disabled state and pending import through theme and tab changes', async () => {
    let finish!: (response: Response) => void;
    const post = () => new Promise<Response>(resolve => { finish = resolve; });
    const { writes, invalidate } = setup('/models', { post });
    await screen.findByRole('table');
    const input = screen.getByRole('textbox', { name: 'Artifact directory' });
    expect(byButton('Import & Activate')).toBeDisabled();
    const path = 'models/output_length/a folder/';
    fireEvent.change(input, { target: { value: path } });
    fireEvent.click(byButton('Import & Activate'));
    await waitFor(() => expect(writes).toHaveLength(1));
    fireEvent.click(byButton('Dark'));
    expect(byButton('Importing…')).toBeDisabled();
    fireEvent.click(tab('Training & Fine-Tuning'));
    await screen.findByText('No recorded training or artifact runs.');
    fireEvent.click(tab('Model Laboratory'));
    expect(screen.getByRole('textbox')).toHaveValue(path);
    expect(byButton('Importing…')).toBeDisabled();
    finish(json({ activated: true }));
    await screen.findByText('Artifact imported and activated.');
    expect(screen.getByRole('textbox')).toHaveValue('');
    expect(writes).toEqual([['/api/v1/registry/import', { path, activate: true }]]);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['registry'] });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['status'] });
  });

  it('sends fallback only for built-ins, keeps each type and rolls back output only', async () => {
    const { writes, invalidate } = setup();
    await screen.findByRole('table');
    for (const id of ['ema', 'roofline', 'other']) {
      fireEvent.click(byButton('Activate ' + id));
      await screen.findByText('Activation completed.');
    }
    fireEvent.click(byButton('Rollback Output Model'));
    await screen.findByText('Output model rollback completed.');
    expect(writes).toEqual([
      ['/api/v1/registry/activate', { artifact_type: 'output_length', model_id: 'fallback' }],
      ['/api/v1/registry/activate', { artifact_type: 'step_latency', model_id: 'fallback' }],
      ['/api/v1/registry/activate', { artifact_type: 'output_length', model_id: 'other' }],
      ['/api/v1/registry/rollback?artifact_type=output_length', undefined],
    ]);
    expect(invalidate).toHaveBeenCalledTimes(8);
  });

  it('retains backend errors and the rejected path across theme changes', async () => {
    const messages = ['Unsafe artifact', 'Feature order mismatch', 'Rollback unavailable'];
    const { writes } = setup('/models', { post: () => json({ detail: messages.shift() }, 400) });
    await screen.findByRole('table');
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'invalid-path' } });
    fireEvent.click(byButton('Import & Activate'));
    await screen.findByText('Unsafe artifact');
    fireEvent.click(byButton('Dark'));
    expect(screen.getByRole('alert')).toHaveTextContent('Unsafe artifact');
    expect(screen.getByRole('textbox')).toHaveValue('invalid-path');
    fireEvent.click(byButton('Activate other'));
    await screen.findByText('Feature order mismatch');
    fireEvent.click(byButton('Rollback Output Model'));
    await screen.findByText('Rollback unavailable');
    expect(writes).toHaveLength(3);
  });

  it('does not assume an output fallback is also a latency fallback', async () => {
    setup('/models', { models: {
      ...registry, fallback_output_active: true, active_output_length: null,
      baselines: [{ ...registry.baselines[0], active: true }, registry.baselines[1]],
      output_length: [],
    } });
    const selectors = within(await screen.findByRole('region', { name: 'Registry selections' }));
    expect(selectors.getByText('ema')).toBeVisible();
    expect(selectors.getAllByText('Fallback')).toHaveLength(1);
    expect(selectors.getAllByText('Active')).toHaveLength(1);
    expect(byButton('Activate roofline')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Activate ema' })).toBeNull();
  });

  it('displays an empty registry only after a successful read', async () => {
    setup('/models', { models: { baselines: [], output_length: [], step_latency: [] } });
    expect(screen.getByText('Loading model registry…')).toBeVisible();
    expect(await screen.findByText('No registered models.')).toBeVisible();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('distinguishes an empty registry from failed queries on both tabs', async () => {
    const { writes } = setup('/models', { models: {}, failure: 'Service offline' });
    expect(await screen.findByRole('alert')).toHaveTextContent('Service offline');
    expect(screen.queryByText('No registered models.')).toBeNull();
    fireEvent.click(tab('Training & Fine-Tuning'));
    expect(await screen.findByRole('alert')).toHaveTextContent('Service offline');
    expect(screen.queryByText('No recorded training or artifact runs.')).toBeNull();
    expect(writes).toHaveLength(0);
  });
});

describe('Recorded training results', () => {
  it('prefers all history rows over artifacts and keeps held-out fields and precision separate', async () => {
    const validation = Array.from({ length: 14 }, (_, i) => ({ model: 'model-' + i, mae: i + '.0700' }));
    const held = { model: 'test-only', mae: '83.11', medae: '15', rmse: '27.48', spearman: '0.478',
      kendall: '0.421', cov_80: '0.82', width: '131.05', overhead_ms: '0.00920' };
    const { writes, reads } = setup('/training', { runs: [
      { run_id: 'artifact', evaluation_metrics: { mae: 33.12 } },
      { run_id: 'val_comparison_all_models', history_rows: validation },
      { run_id: 'test_comparison_final', history_rows: [held] },
    ] });
    const chart = within(await screen.findByRole('region', { name: /14-Model Output-Length Validation Comparison/ }));
    expect(chart.getAllByRole('button')).toHaveLength(14);
    const last = chart.getByRole('button', { name: 'model-13, MAE 13.0700 tokens' });
    fireEvent.pointerEnter(last);
    expect(chart.getByRole('tooltip')).toHaveTextContent('13.0700 tokens');
    fireEvent.keyDown(last, { key: 'Escape' });
    expect(chart.queryByRole('tooltip')).toBeNull();
    const test = within(screen.getByRole('table', { name: /Held-Out/ }));
    expect(test.getAllByRole('columnheader')).toHaveLength(9);
    expect(test.getAllByRole('cell').map(cell => cell.textContent)).toEqual(Object.values(held).slice(1));
    const records = within(screen.getByRole('table', { name: /Recorded Training/ }));
    expect(records.getAllByRole('columnheader')).toHaveLength(6);
    expect(records.getAllByRole('rowheader')).toHaveLength(3);
    fireEvent.click(byButton('Dark'));
    expect(tab('Training & Fine-Tuning')).toHaveAttribute('aria-current', 'page');
    expect(last).toBeVisible();
    expect(reads.filter(r => r !== '/api/v1/status')).toEqual(['/api/v1/training/runs']);
    expect(writes).toHaveLength(0);
  });

  it('uses the original numeric artifact fallback and omits an empty test table', async () => {
    setup('/training', { runs: [
      { run_id: 'val_comparison_all_models', history_rows: [] },
      { run_id: 'recorded', evaluation_metrics: { mae: 0 } },
      { run_id: 'unmeasured', evaluation_metrics: { note: 'Baseline' } },
    ] });
    expect(await screen.findByRole('button', { name: 'recorded, MAE 0 tokens' })).toBeVisible();
    expect(screen.getByText(/Artifact metrics shown/)).toBeVisible();
    expect(screen.queryByRole('table', { name: /Held-Out/ })).toBeNull();
    expect(screen.getByText(/No held-out test results/)).toBeVisible();
    expect(screen.queryByRole('button', { name: /unmeasured, MAE/ })).toBeNull();
  });

  it('shows a missing MAE as unavailable without replacing the recorded comparison', async () => {
    setup('/training', { runs: [
      { run_id: 'artifact', evaluation_metrics: { mae: 7 } },
      { run_id: 'val_comparison_all_models', history_rows: [{ model: 'unknown', mae: '' }] },
    ] });
    const row = await screen.findByRole('button', { name: 'unknown, MAE Unavailable' });
    fireEvent.focus(row);
    expect(screen.getByRole('tooltip')).toHaveTextContent('Unavailable');
    expect(screen.queryByRole('button', { name: /artifact, MAE/ })).toBeNull();
  });
});
