"""Roofline and hardware-aware residual latency cost models.

Preserves the analytical `CostModel`, `GPUSpec`, `ModelSpec`, and `default_cost_model`
for simulation baseline reproducibility, and adds `ResidualLatencyModel` to learn
nonnegative multiplicative corrections (`roofline * exp(residual)`) from real
hardware profiling measurements and support cross-hardware transfer calibration.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class GPUSpec:
    name: str = "A100-40GB"
    peak_flops: float = 312e12     # dense fp16 tensor-core FLOP/s
    mem_bw: float = 1.555e12       # HBM bytes/s
    mem_bytes: float = 40e9
    mfu: float = 0.55              # achievable fraction of peak FLOPs
    bw_eff: float = 0.80           # achievable fraction of peak bandwidth
    step_overhead: float = 0.004   # kernel launch + scheduling + sampling (s)
    per_seq_overhead: float = 2e-5 # per-sequence CPU work (s)


@dataclass
class ModelSpec:
    name: str = "Llama-2-7B"
    n_params: float = 6.7e9
    n_layers: int = 32
    hidden: int = 4096
    n_kv_heads: int = 32
    head_dim: int = 128
    dtype_bytes: int = 2

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        # K and V, every layer
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.dtype_bytes


@dataclass
class CostModel:
    gpu: GPUSpec
    model: ModelSpec
    mem_util: float = 0.90         # fraction of GPU memory the server may use

    def kv_capacity_tokens(self) -> int:
        free = self.gpu.mem_bytes * self.mem_util - self.model.weight_bytes
        free -= 2e9                # activations / workspace
        return max(0, int(free // self.model.kv_bytes_per_token))

    def num_blocks(self, block_size: int) -> int:
        return self.kv_capacity_tokens() // block_size

    def step_time(self, items: Iterable[Tuple[int, int]],
                  pad_tokens: int = 0, pad_ctx: int = 0) -> float:
        """items: (num_new_tokens, context_before) for each scheduled sequence.

        pad_tokens / pad_ctx model wasted work from padding in static batching.
        """
        overhead, t_compute, t_memory = self.breakdown(items, pad_tokens, pad_ctx)
        return overhead + max(t_compute, t_memory)

    def breakdown(self, items: Iterable[Tuple[int, int]],
                  pad_tokens: int = 0, pad_ctx: int = 0) -> Tuple[float, float, float]:
        """Returns (overhead, compute_time, memory_time) for one iteration."""
        m, g = self.model, self.gpu
        tokens = 0
        attn_ctx = 0          # Σ over new tokens of the context they attend to
        kv_read = 0           # tokens of KV read
        n_seqs = 0
        for n, ctx in items:
            tokens += n
            attn_ctx += n * ctx + n * (n + 1) // 2
            kv_read += ctx + n
            n_seqs += 1
        tokens += pad_tokens
        kv_read += pad_ctx
        attn_ctx += pad_ctx
        if tokens == 0:
            return 0.0, 0.0, 0.0
        flops = 2 * m.n_params * tokens + 4 * m.n_layers * m.hidden * attn_ctx
        bytes_ = m.weight_bytes + kv_read * m.kv_bytes_per_token
        t_compute = flops / (g.peak_flops * g.mfu)
        t_memory = bytes_ / (g.mem_bw * g.bw_eff)
        return g.step_overhead + g.per_seq_overhead * n_seqs, t_compute, t_memory

    # ---- persistence (used by the GPU profiler to calibrate) ---------------
    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"gpu": asdict(self.gpu), "model": asdict(self.model),
                       "mem_util": self.mem_util}, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "CostModel":
        with open(path) as f:
            d = json.load(f)
        return cls(GPUSpec(**d["gpu"]), ModelSpec(**d["model"]), d.get("mem_util", 0.9))


def default_cost_model() -> CostModel:
    return CostModel(GPUSpec(), ModelSpec())


RESIDUAL_FEATURE_NAMES = [
    "log1p_prefill",
    "log1p_decode",
    "log1p_seqs",
    "log1p_mean_ctx",
    "log1p_max_ctx",
    "log1p_total_cached",
    "kv_util",
    "log_analytical_s",
    "prefill_ratio",
    "compute_to_mem_ratio",
]


def extract_step_features(
    cost_model: CostModel,
    items: Sequence[Tuple[int, int]],
    kv_util: float = 0.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Build strictly pre-execution features for a candidate batch."""
    if not items:
        return np.zeros(len(RESIDUAL_FEATURE_NAMES), dtype=np.float64), 0.0, 0.0, 0.0

    prefill_tok = sum(n for n, _ in items if n > 1)
    decode_tok = sum(1 for n, _ in items if n == 1)
    n_seqs = len(items)
    ctxs = [ctx for _, ctx in items]
    mean_ctx = float(np.mean(ctxs)) if ctxs else 0.0
    max_ctx = float(max(ctxs)) if ctxs else 0.0
    total_cached = float(sum(ctxs))
    total_tok = max(1, prefill_tok + decode_tok)

    ovh, t_comp, t_mem = cost_model.breakdown(items)
    t_analytical = max(1e-6, ovh + max(t_comp, t_mem))

    feats = np.array([
        math.log1p(prefill_tok),
        math.log1p(decode_tok),
        math.log1p(n_seqs),
        math.log1p(mean_ctx),
        math.log1p(max_ctx),
        math.log1p(total_cached),
        float(np.clip(kv_util, 0.0, 1.0)),
        math.log(t_analytical),
        float(prefill_tok) / float(total_tok),
        float(t_comp) / max(t_mem, 1e-9),
    ], dtype=np.float64)
    return feats, t_analytical, t_comp, t_mem


class ResidualLatencyModel:
    """Learned multiplicative log-ratio residual model over the analytical roofline.

    Predicted step latency = analytical_roofline(batch) * exp(clip(r_theta(x))) * online_ema.
    Always produces strictly nonnegative, physically smooth latency estimates with
    conservative fallback outside the observed training domain.
    """

    def __init__(
        self,
        cost_model: CostModel,
        *,
        version: str = "roofline-analytical-v1",
        weights: Optional[np.ndarray] = None,
        bias: float = 0.0,
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None,
        mlp_w1: Optional[np.ndarray] = None,
        mlp_b1: Optional[np.ndarray] = None,
        mlp_w2: Optional[np.ndarray] = None,
        mlp_b2: Optional[float] = None,
        q_low_log: float = -0.20,
        q_high_log: float = 0.25,
        min_log_factor: float = -1.2,
        max_log_factor: float = 1.5,
    ):
        self.cost = cost_model
        self.version = version
        self.weights = np.zeros(len(RESIDUAL_FEATURE_NAMES)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.feature_mean = np.zeros(len(RESIDUAL_FEATURE_NAMES)) if feature_mean is None else np.asarray(feature_mean, dtype=np.float64)
        self.feature_std = np.ones(len(RESIDUAL_FEATURE_NAMES)) if feature_std is None else np.where(np.asarray(feature_std, dtype=np.float64) > 1e-8, feature_std, 1.0)
        self.mlp_w1 = mlp_w1
        self.mlp_b1 = mlp_b1
        self.mlp_w2 = mlp_w2
        self.mlp_b2 = mlp_b2
        self.q_low_log = float(q_low_log)
        self.q_high_log = float(q_high_log)
        self.min_log_factor = float(min_log_factor)
        self.max_log_factor = float(max_log_factor)
        self.online_correction = 1.0
        self.is_learned = weights is not None or mlp_w1 is not None

    def _predict_log_residual(self, feats: np.ndarray) -> float:
        if not self.is_learned:
            return 0.0
        z = (feats - self.feature_mean) / self.feature_std
        # Conservative OOD damping: clip normalized features to [-4, 4]
        z = np.clip(z, -4.0, 4.0)
        if self.mlp_w1 is not None and self.mlp_w2 is not None:
            h = np.tanh(z @ self.mlp_w1 + self.mlp_b1)
            raw = float((h @ self.mlp_w2).item() + (self.mlp_b2 or 0.0))
        else:
            raw = float(np.dot(z, self.weights) + self.bias)
        return float(np.clip(raw, self.min_log_factor, self.max_log_factor))

    def predict_step(
        self,
        items: Sequence[Tuple[int, int]],
        kv_util: float = 0.0,
    ) -> Tuple[float, float, float, float, float]:
        """Returns (predicted_s, q10_s, q90_s, compute_s, memory_s)."""
        if not items:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        feats, t_ana, t_comp, t_mem = extract_step_features(self.cost, items, kv_util)
        log_r = self._predict_log_residual(feats)
        factor = math.exp(log_r) * self.online_correction
        pred = max(1e-6, t_ana * factor)
        q10 = max(1e-6, pred * math.exp(self.q_low_log))
        q90 = max(pred, pred * math.exp(self.q_high_log))
        return pred, q10, q90, t_comp * factor, t_mem * factor

    def update_online(self, measured_s: float, predicted_s: float, alpha: float = 0.05) -> None:
        if predicted_s <= 0 or measured_s <= 0:
            return
        ratio = float(np.clip(measured_s / predicted_s, 0.25, 4.0))
        self.online_correction += alpha * (ratio - self.online_correction)
        self.online_correction = float(np.clip(self.online_correction, 0.35, 3.0))

    @classmethod
    def fit_linear_residual(
        cls,
        cost_model: CostModel,
        batches: Sequence[Sequence[Tuple[int, int]]],
        measured_s: Sequence[float],
        kv_utils: Optional[Sequence[float]] = None,
        alpha: float = 1.0,
        version: str = "residual-ridge-v2",
    ) -> "ResidualLatencyModel":
        if kv_utils is None:
            kv_utils = [0.2] * len(batches)
        X, y = [], []
        for items, m_s, kv_u in zip(batches, measured_s, kv_utils):
            if not items or m_s <= 0:
                continue
            feats, t_ana, _, _ = extract_step_features(cost_model, items, kv_u)
            X.append(feats)
            y.append(float(np.clip(math.log(m_s / max(t_ana, 1e-7)), -1.5, 1.5)))
        if len(X) < 3:
            return cls(cost_model, version=version)
        Xm = np.vstack(X)
        yv = np.asarray(y, dtype=np.float64)
        mean = Xm.mean(axis=0)
        std = Xm.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        Z = (Xm - mean) / std
        yb = float(yv.mean())
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (yv - yb))
        res = yv - (Z @ w + yb)
        return cls(
            cost_model,
            version=version,
            weights=w,
            bias=yb,
            feature_mean=mean,
            feature_std=std,
            q_low_log=float(min(-0.02, np.percentile(res, 10))),
            q_high_log=float(max(0.02, np.percentile(res, 90))),
        )

    def transfer_adapt(
        self,
        target_batches: Sequence[Sequence[Tuple[int, int]]],
        target_measured_s: Sequence[float],
        target_cost_model: Optional[CostModel] = None,
        mode: str = "head_only",
    ) -> "ResidualLatencyModel":
        """Hardware transfer adaptation: analytical_only | head_only | full_retrain."""
        cm = target_cost_model or self.cost
        if mode == "analytical_only":
            return ResidualLatencyModel(cm, version=f"{self.version}-analytical-transfer")
        if mode == "full_retrain" or not self.is_learned:
            return self.fit_linear_residual(
                cm, target_batches, target_measured_s, version=f"{self.version}-retrained"
            )
        # head_only: keep learned slope weights, re-fit bias & quantile spread on few-shot target data
        ratios = []
        for items, m_s in zip(target_batches, target_measured_s):
            if not items or m_s <= 0:
                continue
            feats, t_ana, _, _ = extract_step_features(cm, items, 0.2)
            base_r = self._predict_log_residual(feats) - self.bias
            target_r = math.log(m_s / max(t_ana, 1e-7))
            ratios.append(target_r - base_r)
        new_bias = float(np.median(ratios)) if ratios else self.bias
        res = np.asarray(ratios) - new_bias if ratios else np.array([-0.1, 0.1])
        return ResidualLatencyModel(
            cm,
            version=f"{self.version}-head-transfer",
            weights=self.weights.copy(),
            bias=float(np.clip(new_bias, -1.2, 1.5)),
            feature_mean=self.feature_mean.copy(),
            feature_std=self.feature_std.copy(),
            q_low_log=float(min(-0.02, np.percentile(res, 10))),
            q_high_log=float(max(0.02, np.percentile(res, 90))),
        )

    def save_safe(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "weights": self.weights,
            "bias": np.array([self.bias], dtype=np.float64),
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
        }
        if self.mlp_w1 is not None:
            arrays["mlp_w1"] = self.mlp_w1
            arrays["mlp_b1"] = self.mlp_b1
            arrays["mlp_w2"] = self.mlp_w2
            arrays["mlp_b2"] = np.array([self.mlp_b2 or 0.0], dtype=np.float64)
        np.savez(os.path.join(out_dir, "weights.npz"), **arrays)
        with open(os.path.join(out_dir, "calibration.json"), "w") as f:
            json.dump({
                "q_low_log": self.q_low_log,
                "q_high_log": self.q_high_log,
                "min_log_factor": self.min_log_factor,
                "max_log_factor": self.max_log_factor,
            }, f, indent=2)

    @classmethod
    def load_safe(cls, artifact_dir: str, cost_model: CostModel, version: str) -> "ResidualLatencyModel":
        data = np.load(os.path.join(artifact_dir, "weights.npz"), allow_pickle=False)
        with open(os.path.join(artifact_dir, "calibration.json")) as f:
            cal = json.load(f)
        return cls(
            cost_model,
            version=version,
            weights=data["weights"],
            bias=float(data["bias"][0]),
            feature_mean=data["feature_mean"],
            feature_std=data["feature_std"],
            mlp_w1=data["mlp_w1"] if "mlp_w1" in data else None,
            mlp_b1=data["mlp_b1"] if "mlp_b1" in data else None,
            mlp_w2=data["mlp_w2"] if "mlp_w2" in data else None,
            mlp_b2=float(data["mlp_b2"][0]) if "mlp_b2" in data else None,
            q_low_log=float(cal.get("q_low_log", -0.2)),
            q_high_log=float(cal.get("q_high_log", 0.25)),
            min_log_factor=float(cal.get("min_log_factor", -1.2)),
            max_log_factor=float(cal.get("max_log_factor", 1.5)),
        )
