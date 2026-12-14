"""A from-scratch GPT-2 that runs *ragged* batches over a *paged* KV cache.

Why write our own instead of calling HuggingFace ``generate``?
``generate`` pads every request to the same length and runs the batch to completion
– it cannot do continuous batching. Here one forward pass takes a flat list of tokens
that belong to different requests (some are prompt chunks, some are single decode
tokens), exactly like vLLM / Sarathi-Serve:

    linear layers (QKV, MLP, LM head)  : run on all T tokens at once  -> big GEMMs
    attention                          : each token attends only to its own request's
                                         KV, gathered from the paged cache via the
                                         request's block table

The parameter names match HuggingFace's GPT-2 checkpoint, so the real ``gpt2``
weights can be loaded (``load_hf_gpt2``). Without internet, use random weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def n_params(self) -> int:
        e, l, v, p = self.n_embd, self.n_layer, self.vocab_size, self.n_positions
        return v * e + p * e + l * (12 * e * e + 13 * e) + 2 * e


class Conv1D(nn.Module):
    """GPT-2's linear layer (weight stored as [in, out])."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_in, n_out) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return torch.addmm(self.bias, x.reshape(-1, x.shape[-1]), self.weight).view(
            *x.shape[:-1], -1)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = nn.Module()
        self.attn.c_attn = Conv1D(cfg.n_embd, 3 * cfg.n_embd)
        self.attn.c_proj = Conv1D(cfg.n_embd, cfg.n_embd)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Module()
        self.mlp.c_fc = Conv1D(cfg.n_embd, 4 * cfg.n_embd)
        self.mlp.c_proj = Conv1D(4 * cfg.n_embd, cfg.n_embd)

    def mlp_forward(self, x):
        return self.mlp.c_proj(F.gelu(self.mlp.c_fc(x), approximate="tanh"))


class PagedKVCache:
    """Physical KV storage: [layer, block, slot-in-block, head, head_dim]."""

    def __init__(self, cfg: GPTConfig, num_blocks: int, block_size: int,
                 device, dtype):
        shape = (cfg.n_layer, num_blocks, block_size, cfg.n_head, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.block_size = block_size

    def bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


@dataclass
class RaggedBatch:
    """Flat description of one iteration (built by the executor)."""
    input_ids: torch.Tensor      # [T]
    positions: torch.Tensor      # [T]  absolute position of each token in its request
    slot_block: torch.Tensor     # [T]  physical block to write this token's K/V
    slot_off: torch.Tensor       # [T]  offset inside that block
    seq_lens_new: List[int]      # tokens of each request in this step (n_i)
    seq_ctx: List[int]           # tokens already cached for each request (ctx_i)
    block_tables: torch.Tensor   # [B, max_blocks] (padded with 0)


class GPT2(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.Module()
        self.transformer.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.transformer.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.transformer.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.transformer.ln_f = nn.LayerNorm(cfg.n_embd)
        nn.init.normal_(self.transformer.wte.weight, std=0.02)
        nn.init.normal_(self.transformer.wpe.weight, std=0.01)

    # ------------------------------------------------------------------------------
    # Reference path: plain causal attention over a full sequence (used by tests)
    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def forward_dense(self, ids: torch.Tensor) -> torch.Tensor:
        cfg, T = self.cfg, ids.shape[0]
        x = self.transformer.wte(ids) + self.transformer.wpe(torch.arange(T, device=ids.device))
        for blk in self.transformer.h:
            q, k, v = blk.attn.c_attn(blk.ln_1(x)).split(cfg.n_embd, dim=-1)
            q, k, v = (t.view(T, cfg.n_head, cfg.head_dim).transpose(0, 1) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk.attn.c_proj(a.transpose(0, 1).reshape(T, cfg.n_embd))
            x = x + blk.mlp_forward(blk.ln_2(x))
        x = self.transformer.ln_f(x)
        return x @ self.transformer.wte.weight.T       # [T, vocab]

    # ------------------------------------------------------------------------------
    # Serving path: ragged batch + paged KV cache
    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def forward_ragged(self, rb: RaggedBatch, cache: PagedKVCache,
                       logits_for: Sequence[int]) -> torch.Tensor:
        """Run one iteration. Returns logits only for flat token indices in `logits_for`."""
        cfg = self.cfg
        H, D, bs = cfg.n_head, cfg.head_dim, cache.block_size
        T = rb.input_ids.shape[0]
        B = len(rb.seq_lens_new)
        dev = rb.input_ids.device
        max_new = max(rb.seq_lens_new)
        max_kv = rb.block_tables.shape[1] * bs

        # flat token -> (request b, row j) for padding queries to [B, max_new]
        b_idx = torch.repeat_interleave(torch.arange(B, device=dev),
                                        torch.tensor(rb.seq_lens_new, device=dev))
        starts = torch.tensor([0] + list(torch.tensor(rb.seq_lens_new).cumsum(0)[:-1]),
                              device=dev)
        j_idx = torch.arange(T, device=dev) - starts[b_idx]

        # attention mask: query j of request b may see key t iff t <= ctx_b + j
        ctx = torch.tensor(rb.seq_ctx, device=dev)
        q_pos = ctx[:, None] + torch.arange(max_new, device=dev)[None, :]          # [B, Q]
        k_pos = torch.arange(max_kv, device=dev)                                     # [K]
        allowed = k_pos[None, None, :] <= q_pos[:, :, None]                          # [B, Q, K]
        mask = torch.zeros(allowed.shape, device=dev, dtype=cache.k.dtype)
        mask.masked_fill_(~allowed, float("-inf"))
        mask = mask[:, None]                                                         # [B,1,Q,K]

        x = self.transformer.wte(rb.input_ids) + self.transformer.wpe(rb.positions)
        for layer, blk in enumerate(self.transformer.h):
            q, k, v = blk.attn.c_attn(blk.ln_1(x)).split(cfg.n_embd, dim=-1)
            q, k, v = (t.view(T, H, D) for t in (q, k, v))
            # 1) write the new K/V into their paged slots
            cache.k[layer, rb.slot_block, rb.slot_off] = k
            cache.v[layer, rb.slot_block, rb.slot_off] = v
            # 2) gather each request's whole KV through its block table
            K = cache.k[layer][rb.block_tables].reshape(B, max_kv, H, D).transpose(1, 2)
            V = cache.v[layer][rb.block_tables].reshape(B, max_kv, H, D).transpose(1, 2)
            # 3) pad queries, attend, unpad
            Q = torch.zeros(B, max_new, H, D, device=dev, dtype=q.dtype)
            Q[b_idx, j_idx] = q
            a = F.scaled_dot_product_attention(Q.transpose(1, 2), K, V, attn_mask=mask)
            a = a.transpose(1, 2)[b_idx, j_idx].reshape(T, cfg.n_embd)
            x = x + blk.attn.c_proj(a)
            x = x + blk.mlp_forward(blk.ln_2(x))
        h = self.transformer.ln_f(x[torch.as_tensor(list(logits_for), device=dev, dtype=torch.long)])
        return h @ self.transformer.wte.weight.T


def load_hf_gpt2(name: str = "gpt2", device="cpu", dtype=torch.float16) -> GPT2:
    """Load real GPT-2 weights through HuggingFace transformers (needs internet once)."""
    from transformers import GPT2LMHeadModel  # imported lazily: optional dependency
    hf = GPT2LMHeadModel.from_pretrained(name)
    c = hf.config
    model = GPT2(GPTConfig(c.vocab_size, c.n_positions, c.n_embd, c.n_layer, c.n_head))
    sd = {k: v for k, v in hf.state_dict().items()
          if not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")
          and k != "lm_head.weight"}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert not missing, missing
    return model.to(device=device, dtype=dtype).eval()


def tiny_config() -> GPTConfig:
    return GPTConfig(vocab_size=512, n_positions=512, n_embd=64, n_layer=2, n_head=4)


def random_model(cfg: Optional[GPTConfig] = None, device="cpu", dtype=torch.float32,
                 seed: int = 0) -> GPT2:
    torch.manual_seed(seed)
    return GPT2(cfg or GPTConfig()).to(device=device, dtype=dtype).eval()


def attention_scale_check(cfg: GPTConfig) -> float:   # pragma: no cover - doc helper
    return 1.0 / math.sqrt(cfg.head_dim)
