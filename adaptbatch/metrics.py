"""Serving metrics.

* TTFT  – time to first token: queueing + prefill. What a chat user feels first.
* TPOT  – time per output token after the first: the "typing speed".
* ITL   – gap between consecutive tokens; its p99 exposes stalls that TPOT averages away.
* E2E   – arrival to last token.
* Throughput – output tokens per second across the whole run.
* SLO attainment – fraction of requests with TTFT <= ttft_slo AND TPOT <= tpot_slo.
* Goodput – requests per second that met the SLO (DistServe, OSDI'24). Throughput
  alone rewards a server that is fast on average but useless for users.
Requests that never finished count as SLO violations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .engine import RunResult


@dataclass
class SLO:
    ttft: float = 2.0      # seconds
    tpot: float = 0.10     # seconds / token


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if a.size else float("nan")


def summarize(res: RunResult, slo: SLO = SLO()) -> Dict[str, float]:
    reqs = res.requests
    done = [r for r in reqs if r.finish_time is not None]
    ttft = np.array([r.ttft for r in done])
    tpot = np.array([r.tpot for r in done])
    e2e = np.array([r.e2e for r in done])
    # inter-token latency of every generated token (exposes decode stalls)
    itl = np.concatenate([np.diff(r.token_times) for r in done if len(r.token_times) > 1]
                         or [np.array([])])
    start = min(r.arrival_time for r in reqs)
    span = max(res.end_time - start, 1e-9)
    out_tokens = sum(r.num_generated for r in done)
    ok = sum(1 for r in done if r.ttft <= slo.ttft and r.tpot <= slo.tpot)
    steps = res.steps
    return {
        "scheduler": res.scheduler,
        "num_requests": len(reqs),
        "completed": len(done),
        "timed_out": int(res.timed_out),
        "throughput_tok_s": out_tokens / span,
        "throughput_req_s": len(done) / span,
        "ttft_mean": float(ttft.mean()) if ttft.size else float("nan"),
        "ttft_p50": _pct(ttft, 50), "ttft_p90": _pct(ttft, 90), "ttft_p99": _pct(ttft, 99),
        "tpot_mean": float(tpot.mean()) if tpot.size else float("nan"),
        "tpot_p50": _pct(tpot, 50), "tpot_p90": _pct(tpot, 90), "tpot_p99": _pct(tpot, 99),
        "itl_p99": _pct(itl, 99), "itl_max": float(itl.max()) if itl.size else float("nan"),
        "e2e_mean": float(e2e.mean()) if e2e.size else float("nan"),
        "e2e_p99": _pct(e2e, 99),
        "slo_attainment": ok / len(reqs),
        "goodput_req_s": ok / span,
        "preemptions": sum(r.num_preemptions for r in reqs),
        "mean_batch_tokens": float(np.mean([s.num_tokens for s in steps])) if steps else 0.0,
        "mean_running": float(np.mean([s.num_running for s in steps])) if steps else 0.0,
        "mean_kv_util": float(np.mean([s.kv_util for s in steps])) if steps else 0.0,
    }


def by_task(res: RunResult) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for task in sorted({r.task for r in res.requests}):
        rs = [r for r in res.requests if r.task == task and r.finish_time is not None]
        if rs:
            out[task] = {"n": len(rs),
                         "ttft_p90": _pct(np.array([r.ttft for r in rs]), 90),
                         "e2e_mean": float(np.mean([r.e2e for r in rs]))}
    return out


def format_table(rows: List[Dict[str, float]]) -> str:
    cols = ["scheduler", "throughput_tok_s", "ttft_p50", "ttft_p99", "tpot_p50",
            "tpot_p99", "itl_p99", "slo_attainment", "goodput_req_s", "preemptions"]
    head = "".join(f"{c:>18}" for c in cols)
    lines = [head]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:>18}" if isinstance(v, str) else f"{v:>18.3f}")
        lines.append("".join(cells))
    return "\n".join(lines)
