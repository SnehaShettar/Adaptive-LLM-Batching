export interface StatusSnapshot {
  execution_mode: string;
  running: boolean;
  scheduler: string;
  model_id: string;
  backend: string;
  device: string;
  dtype: string;
  supports_iteration_control: boolean;
  capabilities: Record<string, unknown>;
  predictor: string;
  fallback_active: boolean;
  iteration: number;
  active_requests: number;
  waiting_requests: number;
  completed_requests: number;
  cancelled_requests: number;
  failed_requests: number;
  total_generated_tokens: number;
  output_tokens_per_s: number;
  requests_per_s: number;
  slo_attainment: number;
  slo_goodput_req_s: number;
  ttft_p99_ms: number;
  tpot_p99_ms: number;
  itl_p99_ms: number;
  kv_used_blocks: number;
  kv_free_blocks: number;
  kv_total_blocks: number;
  kv_block_size: number;
  kv_utilization: number;
  total_preemptions: number;
  ttft_slo: number;
  tpot_slo: number;
  latest_decision: SchedulingDecision | null;
}

export interface SchedulingDecision {
  iteration: number;
  timestamp: number;
  execution_mode: string;
  policy: string;
  controller_mode: string;
  selected_budget: number;
  prefill_tokens: number;
  decode_tokens: number;
  active_seqs: number;
  waiting_seqs: number;
  predicted_compute_s: number;
  predicted_memory_s: number;
  predicted_step_s: number;
  measured_step_s: number;
  roofline_knee_tokens: number;
  kv_util: number;
  kv_allocated_blocks: number;
  kv_reserved_blocks: number;
  kv_total_blocks: number;
  slo_pressure: number;
  selected_req_ids: number[];
  rejected_req_ids: number[];
  preempted_req_ids: number[];
  candidates: Array<{
    budget: number;
    prefill_tokens: number;
    decode_tokens: number;
    predicted_step_s: number;
    predicted_compute_s: number;
    predicted_memory_s: number;
    feasible: boolean;
    score: number;
    ttft_risk: number;
    tpot_risk: number;
    kv_pressure: number;
    preemption_risk: number;
    reason: string;
  }>;
  explanation: string;
}

export async function apiFetch<T = unknown>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) throw await responseError(res);
  return res.json() as Promise<T>;
}

// FastAPI validation errors have a list of details. A disconnected proxy may
// instead send an empty or plain-text body. Consume the response only once.
export async function responseError(res: Response): Promise<Error> {
  const body = await res.text();
  const fallback = `HTTP ${res.status} ${res.statusText}`.trim();
  try {
    const detail = JSON.parse(body)?.detail;
    if (Array.isArray(detail)) {
      return new Error(detail.map(item =>
        [item.loc?.join('.'), item.msg].filter(Boolean).join(' — ')
      ).join('\n') || fallback);
    }
    return new Error(typeof detail === 'string' ? detail : body || fallback);
  } catch {
    return new Error(body || fallback);
  }
}

export const MODE_LABELS: Record<string, { label: string; color: string }> = {
  live_inference: { label: 'LIVE WALL-CLOCK INFERENCE', color: 'emerald' },
  measured_trace_replay: { label: 'MEASURED TRACE REPLAY', color: 'sky' },
  discrete_event_simulation: { label: 'DISCRETE-EVENT SIMULATION', color: 'amber' },
};
