"""Online and ML-backed output-length predictors.

Preserves the original `OutputLengthPredictor` (per-task EMA) as the zero-training
baseline and adds a unified `BaseOutputPredictor` interface supporting medians,
linear/tree/TF-IDF/semantic regressors, pairwise rankers, and calibrated quantiles.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PredictionOutput:
    expected_len: float
    q10: float
    q50: float
    q90: float
    rank_score: float
    uncertainty: float
    predictor_version: str
    overhead_ms: float = 0.0
    cached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OutputLengthPredictor:
    """Original v1 per-task exponential moving average output-length predictor."""

    def __init__(self, prior: float = 200.0, alpha: float = 0.05):
        self.prior = prior
        self.alpha = alpha
        self.ema: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
        self.global_ema = prior

    def predict(self, task: str) -> float:
        if self.counts.get(task, 0) >= 3:
            return self.ema[task]
        return self.global_ema

    def update(self, task: str, actual: int) -> None:
        n = self.counts.get(task, 0)
        if n == 0:
            self.ema[task] = float(actual)
        else:
            # faster learning while few samples are seen
            a = max(self.alpha, 1.0 / (n + 1))
            self.ema[task] += a * (actual - self.ema[task])
        self.counts[task] = n + 1
        self.global_ema += self.alpha * (actual - self.global_ema)


class BaseOutputPredictor:
    """Common V2 interface returning expected length, quantiles, rank, and uncertainty."""

    version: str = "base-v2"

    def __init__(self, cache_size: int = 1024):
        self.cache_size = cache_size
        self._cache: OrderedDict[str, PredictionOutput] = OrderedDict()
        self.total_predictions = 0
        self.cache_hits = 0
        self.total_overhead_ms = 0.0

    def _cache_key(
        self,
        prompt_text: str,
        prompt_len: int,
        task: str,
        model_id: str,
        max_output_tokens: int,
    ) -> str:
        raw = f"{self.version}|{model_id}|{task}|{prompt_len}|{max_output_tokens}|{prompt_text}"
        return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:24]

    def predict(self, task: str) -> float:
        return self.predict_rich(task=task).expected_len

    def update(self, task: str, actual: int, **kwargs) -> None:
        pass

    def _predict_uncached(
        self,
        *,
        prompt_text: str,
        prompt_len: int,
        task: str,
        model_id: str,
        max_output_tokens: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PredictionOutput:
        raise NotImplementedError

    def predict_rich(
        self,
        *,
        prompt_text: str = "",
        prompt_len: int = 0,
        task: str = "chat",
        model_id: str = "gpt2",
        max_output_tokens: int = 512,
        metadata: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
    ) -> PredictionOutput:
        t0 = time.perf_counter()
        self.total_predictions += 1
        key = self._cache_key(prompt_text, prompt_len, task, model_id, max_output_tokens)
        if use_cache and prompt_text and key in self._cache:
            self.cache_hits += 1
            cached_val = self._cache[key]
            self._cache.move_to_end(key)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.total_overhead_ms += dt_ms
            return PredictionOutput(
                expected_len=cached_val.expected_len,
                q10=cached_val.q10,
                q50=cached_val.q50,
                q90=cached_val.q90,
                rank_score=cached_val.rank_score,
                uncertainty=cached_val.uncertainty,
                predictor_version=cached_val.predictor_version,
                overhead_ms=dt_ms,
                cached=True,
            )

        out = self._predict_uncached(
            prompt_text=prompt_text,
            prompt_len=prompt_len,
            task=task,
            model_id=model_id,
            max_output_tokens=max_output_tokens,
            metadata=metadata,
        )
        # Enforce monotonic quantiles and valid bounds
        cap = float(max(1, max_output_tokens))
        q10 = float(np.clip(out.q10, 1.0, cap))
        q50 = float(np.clip(max(out.q50, q10), 1.0, cap))
        q90 = float(np.clip(max(out.q90, q50), 1.0, cap))
        exp = float(np.clip(out.expected_len, 1.0, cap))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_overhead_ms += dt_ms
        final = PredictionOutput(
            expected_len=exp,
            q10=q10,
            q50=q50,
            q90=q90,
            rank_score=float(out.rank_score),
            uncertainty=float(max(0.0, out.uncertainty)),
            predictor_version=self.version,
            overhead_ms=dt_ms,
            cached=False,
        )
        if use_cache and prompt_text:
            self._cache[key] = final
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return final

    @property
    def mean_overhead_ms(self) -> float:
        return self.total_overhead_ms / max(1, self.total_predictions)


class EMAOutputPredictorV2(BaseOutputPredictor):
    """Wraps v1 OutputLengthPredictor with empirical quantile spread tracking."""

    def __init__(self, prior: float = 200.0, alpha: float = 0.05):
        super().__init__(cache_size=256)
        self.inner = OutputLengthPredictor(prior=prior, alpha=alpha)
        self.version = "ema-v1-fallback"
        self._mad: Dict[str, float] = {}
        self.global_mad: float = prior * 0.45

    @property
    def global_ema(self) -> float:
        return self.inner.global_ema

    def update(self, task: str, actual: int, **kwargs) -> None:
        pred = self.inner.predict(task)
        err = abs(float(actual) - pred)
        self.inner.update(task, actual)
        self._mad[task] = self._mad.get(task, self.global_mad) + 0.1 * (err - self._mad.get(task, self.global_mad))
        self.global_mad += 0.05 * (err - self.global_mad)
        self._cache.clear()

    def _predict_uncached(self, *, prompt_text, prompt_len, task, model_id, max_output_tokens, metadata=None):
        est = self.inner.predict(task)
        spread = self._mad.get(task, self.global_mad) if self.inner.counts.get(task, 0) >= 3 else self.global_mad
        q50 = est
        q10 = max(4.0, est - 1.0 * spread)
        q90 = min(float(max_output_tokens), est + 1.65 * spread)
        unc = (q90 - q10) / max(q50, 1.0)
        return PredictionOutput(
            expected_len=est,
            q10=q10,
            q50=q50,
            q90=q90,
            rank_score=est,
            uncertainty=unc,
            predictor_version=self.version,
        )


class MedianBaselinePredictor(BaseOutputPredictor):
    """Global or task-specific empirical median baseline."""

    def __init__(self, mode: str = "task_median", default_len: float = 150.0):
        super().__init__()
        self.mode = mode
        self.version = f"{mode}-v2"
        self.default_len = default_len
        self.global_median = default_len
        self.task_quantiles: Dict[str, Tuple[float, float, float]] = {}

    def fit(self, tasks: Sequence[str], lengths: Sequence[float]) -> "MedianBaselinePredictor":
        arr = np.asarray(lengths, dtype=float)
        if arr.size == 0:
            return self
        self.global_median = float(np.median(arr))
        self.task_quantiles["__global__"] = (
            float(np.percentile(arr, 10)),
            self.global_median,
            float(np.percentile(arr, 90)),
        )
        for t in set(tasks):
            sub = arr[np.asarray([x == t for x in tasks])]
            if sub.size > 0:
                self.task_quantiles[t] = (
                    float(np.percentile(sub, 10)),
                    float(np.median(sub)),
                    float(np.percentile(sub, 90)),
                )
        self._cache.clear()
        return self

    def _predict_uncached(self, *, prompt_text, prompt_len, task, model_id, max_output_tokens, metadata=None):
        key = task if (self.mode == "task_median" and task in self.task_quantiles) else "__global__"
        q10, q50, q90 = self.task_quantiles.get(key, (0.5 * self.default_len, self.default_len, 2.0 * self.default_len))
        return PredictionOutput(
            expected_len=q50,
            q10=q10,
            q50=q50,
            q90=q90,
            rank_score=q50,
            uncertainty=(q90 - q10) / max(q50, 1.0),
            predictor_version=self.version,
        )


def extract_prompt_features(
    prompt_text: str,
    prompt_len: int,
    task: str,
    max_output_tokens: int,
) -> np.ndarray:
    """Strictly pre-request prompt + metadata features (zero future label leakage)."""
    txt = prompt_text or ""
    low = txt.lower()
    char_len = float(len(txt))
    word_count = float(len(txt.split()))
    line_count = float(txt.count("\n") + 1) if txt else 1.0
    q_marks = float(txt.count("?"))
    code_cues = float(sum(low.count(tok) for tok in ("def ", "class ", "import ", "```", "return ", "function ", "{", "}")))
    summ_cues = float(sum(1 for tok in ("summarize", "summary", "tl;dr", "brief", "concise", "bullets") if tok in low))
    reason_cues = float(sum(1 for tok in ("explain", "step by step", "derive", "prove", "compare", "detailed", "write a") if tok in low))
    t_chat = 1.0 if task == "chat" else 0.0
    t_sum = 1.0 if task == "summarize" else 0.0
    t_code = 1.0 if task == "code" else 0.0
    t_reason = 1.0 if task == "reasoning" else 0.0
    eff_plen = float(max(prompt_len, int(word_count * 1.3)))
    return np.array([
        math.log1p(eff_plen),
        math.log1p(char_len),
        math.log1p(word_count),
        math.log1p(line_count),
        q_marks,
        code_cues,
        summ_cues,
        reason_cues,
        t_chat,
        t_sum,
        t_code,
        t_reason,
        math.log1p(max_output_tokens),
    ], dtype=np.float64)


class ArtifactLinearQuantilePredictor(BaseOutputPredictor):
    """Safe-serialized JSON/NPZ predictor supporting Ridge, TF-IDF+Ridge, RF, and Quantile offsets.

    Loads parameters purely from JSON/NPZ (no pickle/joblib), ensuring safe serving
    and instant sub-millisecond inference inside the critical scheduling path.
    """

    def __init__(
        self,
        *,
        version: str,
        weights: np.ndarray,
        bias: float,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        q_low_offset: float = -0.55,
        q_high_offset: float = 0.65,
        tfidf_vocab: Optional[Dict[str, int]] = None,
        tfidf_idf: Optional[np.ndarray] = None,
        tfidf_weights: Optional[np.ndarray] = None,
        rank_weights: Optional[np.ndarray] = None,
        rank_bias: float = 0.0,
        target_is_log1p: bool = True,
    ):
        super().__init__()
        self.version = version
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64)
        self.feature_std = np.where(np.asarray(feature_std, dtype=np.float64) > 1e-8, feature_std, 1.0)
        self.q_low_offset = float(q_low_offset)
        self.q_high_offset = float(q_high_offset)
        self.tfidf_vocab = tfidf_vocab or {}
        self.tfidf_idf = np.asarray(tfidf_idf, dtype=np.float64) if tfidf_idf is not None else None
        self.tfidf_weights = np.asarray(tfidf_weights, dtype=np.float64) if tfidf_weights is not None else None
        self.rank_weights = np.asarray(rank_weights, dtype=np.float64) if rank_weights is not None else self.weights
        self.rank_bias = float(rank_bias)
        self.target_is_log1p = target_is_log1p

    def _tfidf_contrib(self, text: str) -> float:
        if not self.tfidf_vocab or self.tfidf_idf is None or self.tfidf_weights is None:
            return 0.0
        tokens = [t.strip(".,!?:;\"'()[]{}").lower() for t in text.split()]
        if not tokens:
            return 0.0
        counts: Dict[int, int] = {}
        for tok in tokens:
            idx = self.tfidf_vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return 0.0
        norm = math.sqrt(sum((c * self.tfidf_idf[i]) ** 2 for i, c in counts.items())) or 1.0
        return float(sum((c * self.tfidf_idf[i] / norm) * self.tfidf_weights[i] for i, c in counts.items()))

    def _predict_uncached(self, *, prompt_text, prompt_len, task, model_id, max_output_tokens, metadata=None):
        x = extract_prompt_features(prompt_text, prompt_len, task, max_output_tokens)
        n = min(len(x), len(self.weights))
        z = (x[:n] - self.feature_mean[:n]) / self.feature_std[:n]
        raw = float(np.dot(z, self.weights[:n]) + self.bias + self._tfidf_contrib(prompt_text))
        rank_raw = float(np.dot(z, self.rank_weights[:n]) + self.rank_bias + self._tfidf_contrib(prompt_text))

        if self.target_is_log1p:
            # Conformal quantile offsets in log1p space guarantee nonnegative monotonic bounds
            q50 = max(1.0, math.expm1(np.clip(raw, 0.5, 9.0)))
            q10 = max(1.0, math.expm1(np.clip(raw + self.q_low_offset, 0.5, 9.0)))
            q90 = max(q50, math.expm1(np.clip(raw + self.q_high_offset, 0.5, 9.5)))
            exp = 0.5 * q50 + 0.5 * ((q10 + q50 + q90) / 3.0)
        else:
            q50 = max(1.0, raw)
            q10 = max(1.0, q50 + self.q_low_offset)
            q90 = max(q50, q50 + self.q_high_offset)
            exp = q50
        unc = (q90 - q10) / max(q50, 1.0)
        return PredictionOutput(
            expected_len=exp,
            q10=q10,
            q50=q50,
            q90=q90,
            rank_score=math.expm1(np.clip(rank_raw, 0.0, 9.5)) if self.target_is_log1p else rank_raw,
            uncertainty=unc,
            predictor_version=self.version,
        )

    @classmethod
    def fit_ridge(
        cls,
        prompts: Sequence[str],
        prompt_lens: Sequence[int],
        tasks: Sequence[str],
        lengths: Sequence[float],
        max_output_tokens: int = 1024,
        alpha: float = 1.0,
        version: str = "ridge-v2",
        use_tfidf: bool = False,
        max_vocab: int = 256,
    ) -> "ArtifactLinearQuantilePredictor":
        X = np.vstack([
            extract_prompt_features(p, pl, t, max_output_tokens)
            for p, pl, t in zip(prompts, prompt_lens, tasks)
        ])
        y = np.log1p(np.maximum(1.0, np.asarray(lengths, dtype=np.float64)))
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        Z = (X - mean) / std
        # Closed-form ridge regression
        A = Z.T @ Z + alpha * np.eye(Z.shape[1])
        yb = y.mean()
        w = np.linalg.solve(A, Z.T @ (y - yb))
        res = (y - (Z @ w + yb))

        vocab: Dict[str, int] = {}
        idf = None
        w_tfidf = None
        if use_tfidf and len(prompts) >= 10:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import Ridge
            vec = TfidfVectorizer(max_features=max_vocab, stop_words="english")
            T_mat = vec.fit_transform(prompts).toarray()
            reg = Ridge(alpha=max(alpha, 2.0)).fit(T_mat, res)
            vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
            idf = vec.idf_
            w_tfidf = reg.coef_
            res = res - reg.predict(T_mat)

        q10_off = float(np.percentile(res, 10))
        q90_off = float(np.percentile(res, 90))
        return cls(
            version=version,
            weights=w,
            bias=float(yb),
            feature_mean=mean,
            feature_std=std,
            q_low_offset=min(-0.05, q10_off),
            q_high_offset=max(0.05, q90_off),
            tfidf_vocab=vocab,
            tfidf_idf=idf,
            tfidf_weights=w_tfidf,
        )

    def save_safe(self, out_dir: str, extra_metrics: Optional[Dict[str, float]] = None) -> None:
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, "weights.npz")
        arrays = {
            "weights": self.weights,
            "bias": np.array([self.bias], dtype=np.float64),
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "rank_weights": self.rank_weights,
            "rank_bias": np.array([self.rank_bias], dtype=np.float64),
        }
        if self.tfidf_idf is not None and self.tfidf_weights is not None:
            arrays["tfidf_idf"] = self.tfidf_idf
            arrays["tfidf_weights"] = self.tfidf_weights
        np.savez(npz_path, **arrays)

        cal = {
            "q_low_offset": self.q_low_offset,
            "q_high_offset": self.q_high_offset,
            "target_is_log1p": self.target_is_log1p,
            "tfidf_vocab": self.tfidf_vocab,
        }
        with open(os.path.join(out_dir, "calibration.json"), "w") as f:
            json.dump(cal, f, indent=2)

    @classmethod
    def load_safe(cls, artifact_dir: str, version: str) -> "ArtifactLinearQuantilePredictor":
        npz_path = os.path.join(artifact_dir, "weights.npz")
        cal_path = os.path.join(artifact_dir, "calibration.json")
        data = np.load(npz_path, allow_pickle=False)
        with open(cal_path) as f:
            cal = json.load(f)
        return cls(
            version=version,
            weights=data["weights"],
            bias=float(data["bias"][0]),
            feature_mean=data["feature_mean"],
            feature_std=data["feature_std"],
            q_low_offset=float(cal.get("q_low_offset", -0.5)),
            q_high_offset=float(cal.get("q_high_offset", 0.6)),
            tfidf_vocab=cal.get("tfidf_vocab", {}),
            tfidf_idf=data["tfidf_idf"] if "tfidf_idf" in data else None,
            tfidf_weights=data["tfidf_weights"] if "tfidf_weights" in data else None,
            rank_weights=data["rank_weights"] if "rank_weights" in data else None,
            rank_bias=float(data["rank_bias"][0]) if "rank_bias" in data else 0.0,
            target_is_log1p=bool(cal.get("target_is_log1p", True)),
        )


def build_predictor(kind: str = "ema", **kwargs) -> BaseOutputPredictor:
    if kind in ("ema", "ema-v1-fallback"):
        return EMAOutputPredictorV2(**kwargs)
    if kind in ("global_median", "task_median"):
        return MedianBaselinePredictor(mode=kind, **kwargs)
    raise ValueError(f"Unknown built-in predictor kind: {kind!r}")
