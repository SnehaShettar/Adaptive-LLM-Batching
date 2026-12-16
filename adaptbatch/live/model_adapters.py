"""Model adapters for controllable iteration-level serving and external references."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Protocol, Tuple

import torch

from ..cost_model import ModelSpec
from ..gpu.executor import TorchExecutor, _sync
from ..gpu.model import GPT2, GPTConfig, load_hf_gpt2, random_model, tiny_config
from ..kv_cache import BlockManager
from ..request import Request
from ..schedulers.base import SchedulerOutput


@dataclass(frozen=True)
class ModelCatalogEntry:
    model_id: str
    family: str
    adapter: str
    max_context: int
    approx_params: str
    notes: str
    smoke_only: bool = False


SUPPORTED_MODELS: Dict[str, ModelCatalogEntry] = {
    "tiny-random": ModelCatalogEntry(
        model_id="tiny-random",
        family="gpt2",
        adapter="paged_gpt2",
        max_context=512,
        approx_params="0.2M",
        notes="Deterministic tiny random GPT-2 for automated smoke tests only.",
        smoke_only=True,
    ),
    "gpt2": ModelCatalogEntry(
        model_id="gpt2",
        family="gpt2",
        adapter="paged_gpt2",
        max_context=1024,
        approx_params="124M",
        notes="Pretrained GPT-2 with custom paged KV-cache ragged attention.",
    ),
    "distilgpt2": ModelCatalogEntry(
        model_id="distilgpt2",
        family="gpt2",
        adapter="paged_gpt2",
        max_context=1024,
        approx_params="82M",
        notes="Lightweight pretrained DistilGPT2 with custom paged KV-cache ragged attention.",
    ),
    "Qwen/Qwen2.5-0.5B-Instruct": ModelCatalogEntry(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        family="qwen2",
        adapter="hf_causal_lm",
        max_context=4096,
        approx_params="0.5B",
        notes="HuggingFace CausalLM adapter with per-request DynamicCache chunked execution.",
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelCatalogEntry(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        family="qwen2",
        adapter="hf_causal_lm",
        max_context=4096,
        approx_params="1.5B",
        notes="HuggingFace CausalLM adapter with per-request DynamicCache chunked execution.",
    ),
    "Qwen/Qwen2.5-3B-Instruct": ModelCatalogEntry(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        family="qwen2",
        adapter="hf_causal_lm",
        max_context=4096,
        approx_params="3B",
        notes="Requires sufficient RAM/VRAM (recommended GPU or >=16GB unified memory).",
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": ModelCatalogEntry(
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        family="mistral",
        adapter="hf_causal_lm",
        max_context=8192,
        approx_params="7B",
        notes="Optional GPU experiment model (requires >=16GB VRAM in fp16).",
    ),
}


class SimpleByteTokenizer:
    """Deterministic offline tokenizer used solely for tiny-random smoke tests."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.eos_token_id = 0

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        if not raw:
            return [1]
        return [1 + (b % (self.vocab_size - 1)) for b in raw]

    def decode(self, ids: List[int]) -> str:
        # Printable fallback representation for random-weight smoke tests
        chars = []
        for tid in ids:
            if tid == self.eos_token_id:
                continue
            code = 32 + (tid % 95)
            chars.append(chr(code))
        return "".join(chars)


def _select_device(requested: Optional[str] = None) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # Note: paged scatter/gather in float32 works on cpu/cuda; mps is supported for eager HF/PyTorch
        return "mps"
    return "cpu"


def _select_dtype(device: str, requested: Optional[str] = None):
    if requested:
        return getattr(torch, requested)
    if device == "cuda":
        return torch.float16
    return torch.float32


class ModelAdapter(Protocol):
    model_id: str
    backend_name: str
    device: str
    dtype_name: str
    max_context_len: int
    vocab_size: int
    eos_token_id: Optional[int]
    supports_iteration_control: bool
    model_spec: ModelSpec
    capabilities: Dict[str, Any]

    def tokenize(self, text: str) -> List[int]: ...
    def decode_tokens(self, token_ids: List[int]) -> str: ...
    def execute_step(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]: ...
    def release(self, req: Request) -> None: ...


class PagedGPT2Adapter:
    """Custom GPT-2 with paged KV cache and ragged attention (full scheduler control)."""

    backend_name = "custom_paged_gpt2"
    supports_iteration_control = True

    def __init__(
        self,
        model_id: str,
        kv: BlockManager,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.kv = kv
        self.device = device
        self.dtype = dtype
        self.dtype_name = str(dtype).replace("torch.", "")

        if model_id == "tiny-random":
            self.model: GPT2 = random_model(tiny_config(), device=device, dtype=dtype, seed=42)
            self.tokenizer = SimpleByteTokenizer(self.model.cfg.vocab_size)
            self.eos_token_id: Optional[int] = None  # tiny-random runs full requested length
        else:
            from transformers import AutoTokenizer
            self.model = load_hf_gpt2(model_id, device=device, dtype=dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
            self.eos_token_id = getattr(self.tokenizer, "eos_token_id", 50256)

        self.executor = TorchExecutor(self.model, kv, device=device, dtype=dtype, greedy=True)
        c = self.model.cfg
        self.max_context_len = c.n_positions
        self.vocab_size = c.vocab_size
        self.model_spec = ModelSpec(
            name=model_id,
            n_params=float(c.n_params()),
            n_layers=c.n_layer,
            hidden=c.n_embd,
            n_kv_heads=c.n_head,
            head_dim=c.head_dim,
            dtype_bytes=torch.finfo(dtype).bits // 8,
        )
        self.capabilities = {
            "paged_kv": True,
            "chunked_prefill": True,
            "ragged_batch": True,
            "iteration_scheduling": True,
            "preemption_recompute": True,
            "streaming": True,
        }

    def tokenize(self, text: str) -> List[int]:
        if isinstance(self.tokenizer, SimpleByteTokenizer):
            return self.tokenizer.encode(text)
        return self.tokenizer.encode(text, add_special_tokens=False) or [self.eos_token_id or 0]

    def decode_tokens(self, token_ids: List[int]) -> str:
        if isinstance(self.tokenizer, SimpleByteTokenizer):
            return self.tokenizer.decode(token_ids)
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    @staticmethod
    def _sample_logits(logits: torch.Tensor, req: Request) -> int:
        if req.greedy or req.temperature <= 0.0:
            return int(logits.argmax(-1).item())
        scaled = logits.float() / max(req.temperature, 1e-4)
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < req.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = cdf - sorted_probs > req.top_p
            sorted_probs[mask] = 0.0
            total = sorted_probs.sum()
            if total > 0:
                sorted_probs /= total
                choice = torch.multinomial(sorted_probs, 1)
                return int(sorted_idx[choice].item())
        return int(torch.multinomial(probs, 1).item())

    def execute_step(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]:
        if out.empty:
            return 0.0, {}
        rb, last_index = self.executor.build_batch(out)
        _sync(self.device)
        t0 = time.perf_counter()
        logits = self.model.forward_ragged(rb, self.executor.cache, last_index)
        sampled: Dict[int, int] = {}
        for idx, it in enumerate(out.items):
            r = it.req
            if r.num_computed + it.num_tokens == r.known_tokens:
                sampled[r.req_id] = self._sample_logits(logits[idx], r)
        _sync(self.device)
        dt = time.perf_counter() - t0
        return dt, sampled

    def release(self, req: Request) -> None:
        self.executor.release(req)


class HFTransformersAdapter:
    """Architecture-compatible HuggingFace adapter (supports Qwen2.5, Mistral, GPT-2).

    Each active request holds an independent Transformers KV cache (`DynamicCache` / tuple),
    allowing our scheduler to strictly control which requests run and how many chunked
    tokens each processes per iteration. Note that HF's eager forward runs per request in
    the scheduled batch rather than via a single fused ragged PagedAttention kernel.
    """

    backend_name = "hf_transformers_chunked"
    supports_iteration_control = True

    def __init__(
        self,
        model_id: str,
        kv: BlockManager,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        local_files_only: bool = False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.kv = kv
        self.device = device
        self.dtype = dtype
        self.dtype_name = str(dtype).replace("torch.", "")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        ).to(device).eval()
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        cfg = self.model.config
        self.max_context_len = int(
            getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", 2048))
        )
        self.vocab_size = int(getattr(cfg, "vocab_size", 32000))
        n_params = float(sum(p.numel() for p in self.model.parameters()))
        n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 24)))
        hidden = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 1024)))
        n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
        n_heads = int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 8)))
        head_dim = hidden // max(n_heads, 1)
        self.model_spec = ModelSpec(
            name=model_id,
            n_params=n_params,
            n_layers=n_layers,
            hidden=hidden,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dtype_bytes=torch.finfo(dtype).bits // 8,
        )
        self._caches: Dict[int, Any] = {}
        self.capabilities = {
            "paged_kv": False,
            "logical_block_accounting": True,
            "chunked_prefill": True,
            "ragged_batch": False,
            "iteration_scheduling": True,
            "preemption_recompute": True,
            "streaming": True,
            "note": "Uses HF DynamicCache per active request under scheduler token budget.",
        }

    def tokenize(self, text: str) -> List[int]:
        if hasattr(self.tokenizer, "apply_chat_template") and "Instruct" in self.model_id:
            try:
                ids = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if isinstance(ids, list) and ids:
                    return ids
            except Exception:
                pass
        return self.tokenizer.encode(text, add_special_tokens=True) or [self.eos_token_id or 0]

    def decode_tokens(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    @torch.no_grad()
    def execute_step(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]:
        if out.empty:
            return 0.0, {}
        _sync(self.device)
        t0 = time.perf_counter()
        sampled: Dict[int, int] = {}
        for it in out.items:
            r, n = it.req, it.num_tokens
            start = r.num_computed
            if start == 0:
                self._caches.pop(r.req_id, None)
            toks = r.all_token_ids()[start:start + n]
            inp = torch.tensor([toks], device=self.device, dtype=torch.long)
            past = self._caches.get(r.req_id)
            res = self.model(input_ids=inp, past_key_values=past, use_cache=True)
            self._caches[r.req_id] = res.past_key_values
            if start + n == r.known_tokens:
                logits = res.logits[0, -1]
                sampled[r.req_id] = PagedGPT2Adapter._sample_logits(logits, r)
        _sync(self.device)
        dt = time.perf_counter() - t0
        return dt, sampled

    def release(self, req: Request) -> None:
        self._caches.pop(req.req_id, None)


def probe_external_backends() -> Dict[str, Dict[str, Any]]:
    """Report optional external serving backends (MLX, vLLM) without fabricating control."""
    info: Dict[str, Dict[str, Any]] = {}
    for mod_name, desc, iter_ctrl in [
        ("mlx_lm", "Apple Silicon MLX inference reference backend (external scheduler).", False),
        ("vllm", "NVIDIA Linux vLLM engine reference benchmark (internal engine owns iteration batching).", False),
    ]:
        try:
            __import__(mod_name)
            info[mod_name] = {
                "available": True,
                "supports_iteration_control": iter_ctrl,
                "notes": desc,
            }
        except Exception:
            info[mod_name] = {
                "available": False,
                "supports_iteration_control": iter_ctrl,
                "notes": desc,
            }
    return info


def build_model_adapter(
    model_id: str,
    kv: BlockManager,
    device: str = "auto",
    dtype: Optional[str] = None,
    backend: str = "auto",
    local_files_only: bool = False,
) -> ModelAdapter:
    dev = _select_device(device)
    # Custom paged GPT2 uses CPU/CUDA safely; on MPS, float32 cpu fallback is safest for scatter/gather
    if dev == "mps" and backend in ("auto", "custom_paged_gpt2") and model_id in ("tiny-random", "gpt2", "distilgpt2"):
        dev = "cpu"
    dt = _select_dtype(dev, dtype)

    entry = SUPPORTED_MODELS.get(model_id)
    use_paged_gpt2 = (
        backend == "custom_paged_gpt2"
        or (backend == "auto" and (model_id == "tiny-random" or (entry and entry.adapter == "paged_gpt2")))
    )
    if use_paged_gpt2:
        return PagedGPT2Adapter(model_id, kv, device=dev, dtype=dt, local_files_only=local_files_only)
    return HFTransformersAdapter(model_id, kv, device=dev, dtype=dt, local_files_only=local_files_only)
