"""Synthetic workload generation.

Real chat traffic (e.g. ShareGPT, Azure LLM traces) has three properties that make
scheduling hard, and we reproduce all three:

1. **Random arrivals** – Poisson (memoryless) or *bursty* (Gamma inter-arrivals with a
   coefficient of variation > 1).
2. **Heavy-tailed lengths** – prompt and output lengths are log-normal.
3. **Mixed request types** – summarisation has long prompts / short answers, code
   generation has long answers, chat is in between. The type is visible to the
   scheduler (like an API endpoint or system prompt would be) but the exact output
   length is not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .request import Request


@dataclass(frozen=True)
class TaskProfile:
    weight: float
    prompt_median: float
    prompt_sigma: float
    output_median: float
    output_sigma: float


DEFAULT_MIX: Dict[str, TaskProfile] = {
    "chat":      TaskProfile(0.55, 250, 0.8, 180, 0.7),
    "summarize": TaskProfile(0.25, 1400, 0.5, 100, 0.5),
    "code":      TaskProfile(0.20, 450, 0.6, 450, 0.6),
}


@dataclass
class WorkloadConfig:
    rate: float = 4.0               # mean requests / second
    duration: float = 300.0         # seconds of arrivals
    num_requests: Optional[int] = None   # overrides duration if set
    burstiness: float = 1.0         # CV of inter-arrival times (1.0 = Poisson)
    max_prompt: int = 4000
    max_output: int = 1500
    min_len: int = 4
    seed: int = 0
    mix: Optional[Dict[str, TaskProfile]] = None
    vocab_size: Optional[int] = None    # if set, also generate random prompt token ids


def _interarrivals(rng: np.random.Generator, rate: float, cv: float, n: int) -> np.ndarray:
    if cv <= 1.0 + 1e-9:
        return rng.exponential(1.0 / rate, size=n)
    # Gamma with mean 1/rate and coefficient of variation cv
    shape = 1.0 / (cv * cv)
    scale = 1.0 / (rate * shape)
    return rng.gamma(shape, scale, size=n)


def generate(cfg: WorkloadConfig) -> List[Request]:
    rng = np.random.default_rng(cfg.seed)
    mix = cfg.mix or DEFAULT_MIX
    names = list(mix)
    weights = np.array([mix[k].weight for k in names], dtype=float)
    weights /= weights.sum()

    n_guess = cfg.num_requests or int(cfg.rate * cfg.duration * 1.5) + 10
    gaps = _interarrivals(rng, cfg.rate, cfg.burstiness, n_guess)
    times = np.cumsum(gaps)
    if cfg.num_requests is None:
        times = times[times <= cfg.duration]
    else:
        times = times[: cfg.num_requests]

    reqs: List[Request] = []
    for i, t in enumerate(times):
        task = names[rng.choice(len(names), p=weights)]
        p = mix[task]
        plen = int(np.clip(rng.lognormal(np.log(p.prompt_median), p.prompt_sigma),
                           cfg.min_len, cfg.max_prompt))
        olen = int(np.clip(rng.lognormal(np.log(p.output_median), p.output_sigma),
                           cfg.min_len, cfg.max_output))
        ids = None
        if cfg.vocab_size:
            ids = rng.integers(0, cfg.vocab_size, size=plen).tolist()
        reqs.append(Request(req_id=i, arrival_time=float(t), prompt_len=plen,
                            output_len=olen, task=task, prompt_ids=ids))
    return reqs


def summarize(reqs: List[Request]) -> Dict[str, float]:
    if not reqs:
        return {}
    p = np.array([r.prompt_len for r in reqs])
    o = np.array([r.output_len for r in reqs])
    span = reqs[-1].arrival_time - reqs[0].arrival_time
    return {
        "num_requests": len(reqs),
        "observed_rate": len(reqs) / span if span > 0 else float("nan"),
        "prompt_mean": float(p.mean()), "prompt_p99": float(np.percentile(p, 99)),
        "output_mean": float(o.mean()), "output_p99": float(np.percentile(o, 99)),
    }
