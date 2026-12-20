import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HardwareProfilerPage } from '../pages/HardwareProfilerPage';

vi.mock('../api/runtime', () => ({
  useRuntime: () => ({
    status: {
      running: true, execution_mode: 'live_inference', device: 'cpu', dtype: 'float32',
      scheduler: 'harp', model_id: 'gpt2', predictor: 'ema-v1-fallback', fallback_active: true,
    },
    error: null, events: [], pulses: [], eventsError: null,
  }),
}));

const hardware = {
  machine: 'x86_64', cpu_count: 8, system_memory_gb: null, platform: 'Linux',
  cuda_available: true, mps_available: false, device_name: 'NVIDIA A100', precision: 'float16',
  latest_live_profile: null,
  archived_t4_calibration: { gpu: { peak_flops: 47.3e12, mem_bw: 135e9, step_overhead: 0.00476 } },
  archived_t4_raw: { prefill: [[32, 0.003], [64, 0.004]], pred_prefill: [0.002, 0.003] },
};

afterEach(() => vi.unstubAllGlobals());

function setup() {
  let latest: object | null = null;
  let finish!: (result: Response) => void;
  const benchmark = vi.fn((_url: string, _body: unknown) => new Promise<Response>(resolve => { finish = resolve; }));
  vi.stubGlobal('fetch', async (url: string, options?: RequestInit) => {
    if (options?.method === 'POST') return benchmark(url, JSON.parse(String(options.body)));
    if (url === '/api/v1/hardware') return Response.json({ ...hardware, latest_live_profile: latest });
    throw new Error(`Unexpected request to ${url}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter><HardwareProfilerPage /></MemoryRouter>
    </QueryClientProvider>
  );
  return {
    benchmark,
    finish: (result: Response) => finish(result),
    complete: (profile: object) => {
      latest = profile;
      finish(Response.json(profile));
    },
  };
}

function card(name: string) {
  return screen.getByRole('heading', { name }).closest('section')!;
}

describe('Hardware & GPU', () => {
  it('separates inference on CPU, available CUDA hardware and historical T4 measurements', async () => {
    const { benchmark } = setup();
    expect(card('RTX 4500 Ada recheck')).toHaveTextContent('21/31');
    fireEvent.click(screen.getByRole('button',{name:'Show historical T4'}));
    await waitFor(() => expect(card('Archived T4 Calibration')).toHaveTextContent(/47\.3\s*TF\/s/));
    expect(card('Archived T4 Calibration')).toHaveTextContent(/135\s*GB\/s.*4\.76\s*ms/);
    expect(screen.getByText(/Archived — Not Active GPU/i)).toBeInTheDocument();
    expect(card('Active Device').querySelector('.workspace-value')).toHaveTextContent(/^CPU$/);
    expect(card('System RAM').querySelector('.workspace-value')).toHaveTextContent(/^—$/);
    expect(card('Live Effective Compute')).toHaveTextContent(/Not profiled yet/i);
    expect(card('Live Effective Compute')).not.toHaveTextContent(/TF\/s/);
    expect(benchmark).not.toHaveBeenCalled();
  });

  it('keeps the last benchmark distinct from inference and allows read-only series inspection', async () => {
    const { benchmark, complete } = setup();
    await screen.findByText('Not profiled yet');
    fireEvent.click(screen.getByRole('button', { name: /Run Live Micro-Benchmark/i }));
    await waitFor(() => expect(benchmark).toHaveBeenCalledTimes(1));
    expect(screen.getByText('Running')).toBeInTheDocument();
    complete({
      model: 'tiny-random', device: 'cuda', gpu_name: 'NVIDIA A100', dtype: 'float16',
      effective_tflops: 1.2573, effective_bw_gbs: 82.62, step_overhead_ms: 0.253,
      points: [{
        kind: 'decode', label: 'n=1,ctx=128', tokens: 1, n_seqs: 1, ctx: 128, measured_ms: 1.91,
        analytical_ms: 2.19, residual_ms: 1.95,
      }],
    });
    expect(await screen.findByText('Completed')).toBeInTheDocument();
    expect(card('Live Effective Compute')).toHaveTextContent(/1\.2573\s*TF\/s.*82\.62\s*GB\/s.*0\.253\s*ms/);
    expect(screen.getByText('Last benchmark · CUDA · float16')).toBeInTheDocument();
    expect(card('Active Device').querySelector('.workspace-value')).toHaveTextContent(/^CPU$/);
    const measured = screen.getByRole('button', { name: 'Measured' });
    fireEvent.click(measured);
    expect(measured).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('button',{name:'RTX median'})).toHaveAttribute('aria-pressed','true');
    fireEvent.click(screen.getByRole('button',{name:'Show historical T4'}));
    expect(screen.getByRole('button', { name: 'T4 Measured' })).toHaveAttribute('aria-pressed', 'true');
    expect(benchmark).toHaveBeenCalledTimes(1);
  });

  it('runs the original benchmark once and restores its control after a server error', async () => {
    const { benchmark, finish } = setup();
    const run = await screen.findByRole('button', { name: /Run Live Micro-Benchmark/i });
    await waitFor(() => expect(run).toBeEnabled());
    fireEvent.click(run);
    await waitFor(() => expect(benchmark).toHaveBeenCalledWith('/api/v1/hardware/profile', {
      model_name: 'tiny-random', reps: 3,
    }));
    expect(run).toBeDisabled();
    fireEvent.click(run);
    finish(Response.json({ detail: 'Profiling device unavailable' }, { status: 503 }));
    expect(await screen.findByText(/Profiling device unavailable/)).toBeInTheDocument();
    expect(run).toBeEnabled();
    expect(benchmark).toHaveBeenCalledTimes(1);
    expect(card('Live Effective Compute')).not.toHaveTextContent(/TF\/s/);
  });
});
