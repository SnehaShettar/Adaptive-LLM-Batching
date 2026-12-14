import pytest

from adaptbatch.cost_model import default_cost_model
from adaptbatch.kv_cache import BlockManager, OutOfBlocks


def test_block_alloc_and_free():
    bm = BlockManager(num_blocks=10, block_size=16)
    bm.grow(1, 17)                    # 2 blocks
    assert bm.blocks_held(1) == 2 and bm.num_free == 8
    bm.grow(1, 32)                    # still 2 blocks
    assert bm.blocks_held(1) == 2
    bm.grow(2, 100)                   # 7 blocks
    assert bm.num_free == 1
    with pytest.raises(OutOfBlocks):
        bm.grow(3, 33)
    bm.check_invariants()
    assert bm.free(2) == 7 and bm.num_free == 8
    bm.check_invariants()


def test_decode_is_memory_bound_and_batching_helps():
    cm = default_cost_model()
    t1 = cm.step_time([(1, 500)])
    t32 = cm.step_time([(1, 500)] * 32)
    # 32x the tokens for far less than 32x the time
    assert t32 < 3 * t1
    assert 32 / t32 > 10 / t1


def test_prefill_scales_with_tokens():
    cm = default_cost_model()
    short = cm.step_time([(256, 0)])
    long = cm.step_time([(2048, 0)])
    assert long > 5 * short


def test_kv_capacity_reasonable():
    cm = default_cost_model()
    cap = cm.kv_capacity_tokens()
    assert 20_000 < cap < 60_000     # 7B on 40 GB: ~0.5 MB per token
