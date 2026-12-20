import React from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PlaygroundPage } from '../pages/PlaygroundPage';

const status = {
  running: true, scheduler: 'harp', model_id: 'gpt2', device: 'cpu',
  backend: 'custom_paged_gpt2', predictor: 'ema-v1-fallback', fallback_active: true,
  active_requests: 0, waiting_requests: 0, completed_requests: 0, failed_requests: 0, cancelled_requests: 0,
};
const models = [
  { model_id: 'tiny-random', approx_params: '0.2M', smoke_only: true },
  { model_id: 'gpt2', approx_params: '124M' },
  { model_id: 'Qwen/Qwen2.5-3B-Instruct', approx_params: '3B' },
];

vi.mock('../api/runtime', () => ({ useRuntime: () => ({ status, error: null }) }));
vi.mock('../components/LiveExecution', () => ({ LiveExecution: () => null }));

afterEach(() => vi.unstubAllGlobals());

async function setup(response: Response, requests: unknown[] = []) {
  const post = vi.fn((_url: string, _body: unknown) => response);
  vi.stubGlobal('fetch', async (url: string, options?: RequestInit) => {
    if (options?.method === 'POST') return post(url, options.body && JSON.parse(String(options.body)));
    if (url === '/api/v1/models/supported') return Response.json({ models });
    if (url.startsWith('/api/v1/inference/requests')) return Response.json({ requests });
    throw new Error(`Unexpected request to ${url}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><PlaygroundPage /></QueryClientProvider>);
  await screen.findByRole('option', { name: /Qwen/ });
  return post;
}

describe('Live inference playground', () => {
  it('offers every model from the registry and submits its unmodified ID', async () => {
    const post = await setup(Response.json({ ...status, model_id: models[2].model_id }));
    const selector = screen.getByRole('combobox', { name: 'Inference Model' }) as HTMLSelectElement;
    expect(selector.value).toBe(status.model_id);
    expect(Array.from(selector.options, o => o.value)).toEqual(models.map(m => m.model_id));
    expect(selector.options[2]).toHaveTextContent('3B');
    fireEvent.change(selector, { target: { value: models[2].model_id } });
    await waitFor(() => expect(post).toHaveBeenCalledWith('/api/v1/settings', expect.objectContaining({
      model_id: models[2].model_id,
    })));
  });

  it('submits the prompt and renders a token split across UTF-8 chunks before completion', async () => {
    let writer!: ReadableStreamDefaultController<Uint8Array>;
    const stream = new ReadableStream<Uint8Array>({ start(controller) { writer = controller; } });
    const post = await setup(new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } }));
    const prompt = 'def greet():\n    return';
    fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: prompt } });
    fireEvent.change(screen.getByLabelText('Task Type'), { target: { value: 'code' } });
    fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: '0' } });
    fireEvent.click(screen.getByRole('button', { name: 'Stream Prompt' }));
    await waitFor(() => expect(post).toHaveBeenCalledWith('/api/v1/inference/submit/stream', {
      prompt_text: prompt, task: 'code', max_output_tokens: 32, priority: 0,
      temperature: 0, greedy: true, top_p: 1, ttft_slo: 2, tpot_slo: 0.1,
    }));

    const request = {
      req_id: 42, correlation_id: 'sample', task: 'code', priority: 0, state: 'waiting',
      prompt_text: prompt, prompt_len: 5, max_output_tokens: 32, num_generated: 0,
      generated_text: '', num_computed: 0, num_preemptions: 0,
    };
    const event = (data: unknown) => new TextEncoder().encode(`data: ${JSON.stringify(data)}\n\n`);
    writer.enqueue(event({ type: 'queued', request }));
    const output = 'café\n    return';
    const token = event({ type: 'token', req_id: 42, num_generated: 1, full_text: output, finished: false });
    const split = token.indexOf(0xc3) + 1;
    writer.enqueue(token.slice(0, split));
    writer.enqueue(token.slice(split));
    expect((await screen.findAllByText('café return'))[0].textContent).toBe(output);
    writer.enqueue(event({ type: 'completed', request: {
      ...request, state: 'finished', num_generated: 1, generated_text: output, stop_reason: 'eos',
    } }));
    writer.close();
    await waitFor(() => expect(screen.getByRole('button', { name: 'Stream Prompt' })).toBeEnabled());
  });

  it('protects active requests during model changes and shows timeouts as failures', async () => {
    const details = {
      task: 'chat', priority: 0, prompt_text: 'Hello', prompt_len: 1, max_output_tokens: 32,
      num_generated: 2, generated_text: 'Hi', ttft_s: 0.005,
    };
    const post = await setup(Response.json({ cancelled: true, req_id: 5 }), [
      { ...details, req_id: 5, correlation_id: 'a', state: 'running' },
      { ...details, req_id: 4, correlation_id: 'b', state: 'finished', timed_out: true, stop_reason: 'timeout' },
    ]);
    expect(await screen.findByText('failed')).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Inference Model' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(post).toHaveBeenCalledWith('/api/v1/inference/cancel/5', undefined));
  });

  it('keeps the four concurrent presets and reports per-request failures on HTTP success', async () => {
    const post = await setup(Response.json({
      submitted: 4, requests: [{ req_id: 1 }, { req_id: 2 }, { req_id: 3 }, { correlation_id: 'x-3', error: 'Queue full' }],
    }));
    fireEvent.click(screen.getByRole('button', { name: 'Send 4 Concurrent Requests' }));
    expect(await screen.findByText(/Queue full/)).toBeInTheDocument();
    const preset = (task: string, max_output_tokens: number, priority: number) => expect.objectContaining({
      task, max_output_tokens, priority, temperature: 0.7, top_p: 1, greedy: false, ttft_slo: 2, tpot_slo: 0.1,
    });
    expect(post).toHaveBeenCalledWith('/api/v1/inference/batch', { requests: [
      preset('chat', 32, 1), preset('code', 36, 0), preset('summarize', 28, 2), preset('chat', 32, -1),
    ] });
  });
});
