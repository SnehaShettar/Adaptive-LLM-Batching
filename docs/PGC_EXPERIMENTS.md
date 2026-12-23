# ATLAS GPU experiments | December 2026

Open the recorded experiments link below Performance on Overview, or visit /atlas-pgc.html on the frontend. The table is a dated snapshot. It does not replace runtime telemetry.

## Opt-in trial

Before launching the gateway, set ADAPTBATCH_FAST_CPU=1 and ADAPTBATCH_NUM_BLOCKS=1536. Use GPT-2 and harp to exercise the same model family. The first switch indexes active request objects and skips unused features for an untrained analytical residual only. Learned latency models keep their feature computation. The running queue assumes unique request IDs and scheduler-managed append/remove. The second switch increases cache capacity and VRAM demand. Restart without the overrides to restore defaults.

Run python -m unittest discover -s tests -p test_pgc_fast.py from the repository root. Before deployment check concurrent requests, completions, KV release, error counts and latency on the live gateway. The benchmark used a separate experimental implementation with an analytical latency model. Do not assume the same gains with trained predictors or HTTP traffic.

## Evidence under results/pgc

- precision contains 27 fixed-batch trials. Divide generated tokens by seconds and take the median of three trials for each combination. Compare GPU FP32 with CPU FP32 for device speedup. Compare GPU FP16 with GPU FP32 for precision effects. Peak allocation is PyTorch memory, not whole-board consumption.
- sustained and scale contain 18 and 27 windows for the scheduler comparison. Static forms batches of four. Burst size is offered work, not guaranteed concurrent execution.
- kv and cpu contain 16 windows each. Compare matching variants within each experiment. Window medians include per-window P95 values. The 128-request CPU experiment changed both membership lookup and prediction overhead. Across the recorded first bursts, relative request IDs matched but budgets and prefill sizes could differ. These results do not guarantee identical decisions or generated text.
- live records one separate HTTP demonstration with an active trained output predictor. trace contains 1,470 kernel events and step details from a separate short capture. Do not combine their timings.
- Environment files, trial rows and summaries are preserved. Detailed source ZIPs remain separate. All numbers describe one Windows RTX 4500 Ada machine and synthetic inputs. Sampled GPU utilisation and power include other processes.
