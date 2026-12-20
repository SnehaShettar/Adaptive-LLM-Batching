import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';

const snapshot = {
  execution_mode: 'live_inference', running: true, device: 'cpu', scheduler: 'harp',
  model_id: 'tiny-random', dtype: 'float32', waiting_requests: 0, active_requests: 0,
  completed_requests: 0, failed_requests: 0, cancelled_requests: 0, total_preemptions: 0,
  kv_total_blocks: 256, kv_used_blocks: 0, kv_utilization: 0, output_tokens_per_s: 0,
  total_generated_tokens: 0, requests_per_s: 0, slo_attainment: 1, latest_decision: null,
};

class Stream {
  onmessage?: (e: { data: string }) => void;
  onerror?: () => void;
  close = vi.fn();
  emit(event_id: number, event_type: string, req_id: number | null = null) {
    const event = { event_id, event_type, timestamp: 1000 + event_id / 10000, req_id, payload: {} };
    this.onmessage?.({ data: JSON.stringify(event) });
  }
}

async function setup() {
  const connections: Stream[] = [];
  vi.stubGlobal('EventSource', class extends Stream {
    constructor() { super(); connections.push(this); }
  });
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (url.endsWith('/status')) return Response.json(snapshot);
    if (url.includes('/logs')) return Response.json({
      events: [{ event_id: 2, timestamp: 1000, event_type: 'REQUEST_COMPLETED', req_id: 1, payload: {} }],
    });
    return Response.json({ points: [], requests: [], models: [] });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter><AppRoutes /></MemoryRouter>
    </QueryClientProvider>
  );
  await waitFor(() => expect(connections).toHaveLength(1));
  return { ...view, connections, stream: connections[0] };
}

afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
  sessionStorage.clear();
});

describe('Runtime dashboard', () => {
  it('does not present default 100% attainment with no completions or replay historical events', async () => {
    const { container, stream } = await setup();
    expect(screen.getByText('No completed requests')).toBeInTheDocument();
    expect(screen.queryByText('100.0')).not.toBeInTheDocument();
    expect(screen.getByText('REQUEST_COMPLETED')).toBeInTheDocument();
    stream.emit(2, 'REQUEST_COMPLETED', 1);
    await act(() => new Promise(resolve => setTimeout(resolve, 100)));
    expect(container.querySelector('.spark')).toBeNull();
  });

  it('retains early request identities during fast decode bursts, with manual inspection independent of execution', async () => {
    const { container, stream } = await setup();
    fireEvent.click(screen.getByRole('button', { name: 'Inspect Request Queue' }));
    stream.emit(3, 'REQUEST_QUEUED', 12);
    stream.emit(4, 'REQUEST_QUEUED', 13);
    stream.emit(5, 'PREFILL_EXECUTED');
    for (let id = 6; id < 450; ++id) stream.emit(id, 'DECODE_EXECUTED');
    stream.emit(450, 'TOKEN_GENERATED', 13);
    await waitFor(() => expect(container.querySelectorAll('[data-path="queue"] .spark')).toHaveLength(2));
    expect(container.querySelector('[data-path="response"] [data-request="13"]')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Request Queue' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Live follow' })).toHaveAttribute('aria-pressed', 'false');
    expect(vi.mocked(fetch).mock.calls.every(([, init]) => !init?.method)).toBe(true);
    act(() => stream.onerror?.());
    expect(container.querySelector('.spark')).toBeNull();
    expect(screen.getByText('Feed offline')).toBeInTheDocument();
    expect(stream.close).toHaveBeenCalled();
  });

  it('reports admission failures even when the gateway has no request ID or history row', async () => {
    const { container, stream } = await setup();
    stream.emit(3, 'REQUEST_FAILED');
    await waitFor(() => expect(container.querySelector('.topology-state')).toHaveTextContent(/^Failed$/));
    fireEvent.click(screen.getByRole('link', { name: 'Inference Playground' }));
    await waitFor(() => expect(container.querySelector('.execution-state')).toHaveTextContent(/^Failed$/));
    expect(container.querySelector('.spark')).toBeNull();
  });

  it('does not treat a rejected model as ready on repeat visits', async () => {
    sessionStorage.setItem('atlas_failed_model', snapshot.model_id);
    await setup();
    expect(screen.getByText('Model load unconfirmed')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('link', { name: 'Inference Playground' }));
    expect(screen.getByRole('button', { name: 'Stream Prompt' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Send 4 Concurrent Requests' })).toBeDisabled();
  });

  it('keeps eleven navigation entries and preserves form values and the live feed across theme changes', async () => {
    const { connections, stream } = await setup();
    const primary = within(screen.getByRole('navigation', { name: 'Primary' }));
    expect(primary.getAllByRole('link')).toHaveLength(11);
    fireEvent.click(primary.getByRole('link', { name: 'Inference Playground' }));
    const prompt = screen.getByLabelText('Prompt');
    fireEvent.change(prompt, { target: { value: 'Line one\nLine two' } });
    fireEvent.change(screen.getByLabelText('Priority'), { target: { value: '7' } });
    for (const label of ['Dark', 'Light']) {
      fireEvent.click(screen.getByRole('button', { name: label }));
      expect(localStorage.getItem('atlas_theme')).toBe(label.toLowerCase());
      expect(screen.getByLabelText('Prompt')).toHaveValue('Line one\nLine two');
      expect(screen.getByLabelText('Priority')).toHaveValue(7);
    }
    expect(connections).toHaveLength(1);
    expect(stream.close).not.toHaveBeenCalled();
    fireEvent.click(primary.getByRole('button', { name: 'Model Management pages' }));
    expect(primary.getByRole('link', { name: 'Training & Fine-Tuning' })).toHaveAttribute('href', '/training');
  });
});
