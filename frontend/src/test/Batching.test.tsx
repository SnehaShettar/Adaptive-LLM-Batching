import { fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { SchedulingDecision } from '../api/client';
import { AdaptiveBatchingPage } from '../pages/AdaptiveBatchingPage';

function decision(iteration: number): SchedulingDecision {
  const candidate = {
    budget: 32, prefill_tokens: 0, decode_tokens: 1, predicted_step_s: 0.00124,
    predicted_compute_s: 0.000001, predicted_memory_s: 0.000015, feasible: true,
    score: -0.492123456789, ttft_risk: 0.003, tpot_risk: 0.025,
    kv_pressure: 0, preemption_risk: 0, reason: 'feasible',
  };
  return {
    iteration, timestamp: 1000 + iteration, execution_mode: 'live_inference', policy: 'harp',
    controller_mode: 'kv_protect', selected_budget: 32, prefill_tokens: 0, decode_tokens: 1,
    active_seqs: 1, waiting_seqs: 1, predicted_compute_s: 0.000001, predicted_memory_s: 0.000015,
    predicted_step_s: 0.00124, measured_step_s: 0.001335, roofline_knee_tokens: 8,
    kv_util: 0.25, kv_allocated_blocks: 16, kv_reserved_blocks: 2, kv_total_blocks: 64,
    slo_pressure: 0, selected_req_ids: [iteration], rejected_req_ids: [110], preempted_req_ids: [],
    candidates: [
      { ...candidate, budget: 64, score: 1e9, feasible: false, reason: 'empty batch' },
      candidate,
    ],
    explanation: `Controller rationale ${iteration}`,
  };
}

afterEach(() => vi.unstubAllGlobals());

describe('Adaptive batching history', () => {
  it('exposes the whole snapshot and pins real decisions across refreshes without issuing requests', () => {
    vi.stubGlobal('fetch', vi.fn());
    const decisions = Array.from({ length: 50 }, (_, i) => decision(100 + 2 * i));
    const { rerender } = render(<AdaptiveBatchingPage decisions={decisions} />);
    expect(screen.getAllByRole('option')).toHaveLength(50);
    expect(screen.getByText('Controller rationale 198')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Next iteration' })).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Jump to iteration'), { target: { value: '100' } });
    expect(screen.getByRole('button', { name: 'Previous iteration' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Next iteration' }));
    rerender(<AdaptiveBatchingPage decisions={[...decisions.slice(1), decision(200)]} />);
    expect(screen.getByText('Controller rationale 102')).toBeInTheDocument();
    expect(screen.getByText('Inspected iteration #102')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Follow latest' }));
    expect(screen.getByText('Controller rationale 200')).toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });

  it('keeps historical candidates in the original order with exact scores, feasibility and reasons', () => {
    render(<AdaptiveBatchingPage decisions={[decision(1), { ...decision(2), candidates: [] }]} />);
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Previous iteration' }));
    fireEvent.click(screen.getByLabelText('Full precision'));
    const [header, first, second] = screen.getAllByRole('row');
    expect(within(header).getAllByRole('columnheader')).toHaveLength(13);
    expect(within(first).getByText('64')).toBeInTheDocument();
    expect(within(first).getByText('Infeasible')).toBeInTheDocument();
    expect(within(first).getByText('empty batch')).toBeInTheDocument();
    expect(within(second).getByText('Selected')).toBeInTheDocument();
    expect(within(second).getByText('Feasible')).toBeInTheDocument();
    expect(within(second).getByText('-0.492123456789')).toBeInTheDocument();
    expect(within(second).getByText('1.24')).toBeInTheDocument();
  });

  it('does not substitute newer data after an iteration expires or its identifier is reused', () => {
    const { rerender } = render(<AdaptiveBatchingPage decisions={[decision(1), decision(2)]} />);
    fireEvent.click(screen.getByRole('button', { name: /Iteration #1 kv_protect/ }));
    rerender(<AdaptiveBatchingPage decisions={[{ ...decision(1), timestamp: 9999 }, decision(3)]} />);
    expect(screen.getByRole('status')).toHaveTextContent('Iteration #1 is no longer available');
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    expect(screen.queryByText('Controller rationale 3')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Follow latest' }));
    expect(screen.getByText('Controller rationale 3')).toBeInTheDocument();
  });

  it('shows empty history and avoids inventing a candidate when the final budget was clamped', () => {
    const { rerender } = render(<AdaptiveBatchingPage decisions={[]} />);
    expect(screen.getByRole('status')).toHaveTextContent('No iterations available');
    rerender(<AdaptiveBatchingPage decisions={[{ ...decision(4), selected_budget: 48 }]} />);
    expect(screen.getByText(/No candidate matches/)).toBeInTheDocument();
    expect(screen.queryByText('Selected')).not.toBeInTheDocument();
  });
});
