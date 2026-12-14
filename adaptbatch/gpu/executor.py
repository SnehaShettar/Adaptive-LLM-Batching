"""TorchExecutor: plugs the real model into the same engine as the simulator.

``engine.run(scheduler, requests, TorchExecutor(...))`` replays the arrival trace on a
virtual clock, but every iteration is *really executed* on the GPU and the clock
advances by the measured (cuda-synchronised) step time. Same schedulers, same
metrics, real kernels.
"""
from __future__ import annotations

import time
from typing import Dict, Tuple

import torch

from ..kv_cache import BlockManager
from ..schedulers.base import SchedulerOutput
from .model import GPT2, PagedKVCache, RaggedBatch


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


class TorchExecutor:
    def __init__(self, model: GPT2, kv: BlockManager, device="cuda", dtype=torch.float16,
                 greedy: bool = True):
        self.model = model
        self.kv = kv
        self.device = device
        self.cache = PagedKVCache(model.cfg, kv.num_blocks, kv.block_size, device, dtype)
        self.greedy = greedy
        self.max_pos = model.cfg.n_positions

    def build_batch(self, out: SchedulerOutput):
        bs = self.kv.block_size
        ids, pos, sb, so, n_new, ctxs, tables = [], [], [], [], [], [], []
        last_index = []
        flat = 0
        for it in out.items:
            r, n = it.req, it.num_tokens
            start = r.num_computed
            toks = r.all_token_ids()[start:start + n]
            assert len(toks) == n, "token ids missing for request"
            assert start + n <= self.max_pos, "sequence longer than model context"
            table = self.kv.table(r.req_id)
            for p, t in zip(range(start, start + n), toks):
                ids.append(t)
                pos.append(p)
                sb.append(table[p // bs])
                so.append(p % bs)
            n_new.append(n)
            ctxs.append(start)
            tables.append(table)
            flat += n
            last_index.append(flat - 1)
        width = max(len(t) for t in tables)
        bt = torch.zeros(len(tables), width, dtype=torch.long)
        for i, t in enumerate(tables):
            bt[i, :len(t)] = torch.tensor(t)
        dev = self.device
        rb = RaggedBatch(
            input_ids=torch.tensor(ids, device=dev), positions=torch.tensor(pos, device=dev),
            slot_block=torch.tensor(sb, device=dev), slot_off=torch.tensor(so, device=dev),
            seq_lens_new=n_new, seq_ctx=ctxs, block_tables=bt.to(dev))
        return rb, last_index

    def execute(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]:
        rb, last_index = self.build_batch(out)
        _sync(self.device)
        t0 = time.perf_counter()
        logits = self.model.forward_ragged(rb, self.cache, last_index)
        if self.greedy:
            tokens = logits.argmax(-1)
        else:
            tokens = torch.multinomial(torch.softmax(logits.float(), -1), 1).squeeze(-1)
        tokens = tokens.tolist()
        _sync(self.device)
        dt = time.perf_counter() - t0
        sampled = {}
        for it, tok in zip(out.items, tokens):
            r = it.req
            if r.num_computed + it.num_tokens == r.known_tokens:   # this chunk ends the known text
                sampled[r.req_id] = int(tok)
        return dt, sampled

    def release(self, req) -> None:
        pass   # blocks are returned by the BlockManager; stale data is simply overwritten
