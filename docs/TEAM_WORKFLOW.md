# Team workflow and Git plan

Team 1 · Project 14 — Bhoomi B, Sneha, Sanket Y U

## Ownership (suggested)

| Member | Owns | Explains in viva |
|---|---|---|
| **Bhoomi B** | `request.py`, `workload.py`, `metrics.py`, `benchmarks/` | workload model, TTFT/TPOT/goodput, experiments |
| **Sneha** | `kv_cache.py`, `cost_model.py`, `engine.py`, baselines (`static`, `continuous`) | paged KV cache, roofline model, continuous batching |
| **Sanket Y U** | `chunked.py`, `adaptive.py`, `predictor.py`, `gpu/` | adaptive scheduler, knee, real GPU engine |

Everyone must be able to explain the whole pipeline end to end.

## Branching

```
main            always green (pytest passes)
└─ feat/<topic> one branch per feature, merged by pull request after review
```

```bash
git checkout -b feat/kv-cache
# ...work, run pytest...
git add -A && git commit -m "feat: paged KV-cache block manager"
git push -u origin feat/kv-cache      # open a PR, a teammate reviews, merge
```

Commit message style (Conventional Commits): `feat:`, `fix:`, `test:`, `docs:`,
`perf:`, `chore:`, `refactor:` + one-line summary, blank line, why.

## Commit history of this repository (rebuild it yourself in this order)

| # | Commit | Who (suggested) |
|---|---|---|
| 1 | chore: project scaffold, README and requirements | all |
| 2 | feat: request life-cycle and synthetic workload generator | Bhoomi |
| 3 | feat: paged KV-cache block manager and roofline GPU cost model | Sneha |
| 4 | feat: simulation engine, metrics and static/dynamic/continuous baselines | Sneha + Bhoomi |
| 5 | feat: chunked-prefill baseline and adaptive scheduler with length predictor | Sanket |
| 6 | feat(adaptive): SLO-pressure catch-up mode gated on KV headroom | Sanket |
| 7 | feat: CLI, experiment suite (E1-E5) and plotting | Bhoomi |
| 8 | feat(gpu): from-scratch GPT-2 with paged KV cache and ragged batching | Sanket + Sneha |
| 9 | feat(gpu): device profiler/calibration and real-trace runner | Sanket |
| 10 | docs: design notes, experiment results and headline numbers | all |
| 11 | docs: team workflow and git plan | all |
| 12 | docs: presentation deck and study guide | all |

Tag milestones: `git tag -a v0.1-baselines`, `v0.2-adaptive`, `v1.0-final`.

## Definition of done for every commit
1. `pytest -q` passes.
2. New behaviour has a test.
3. Numbers quoted in docs/slides come from `results/*.csv` produced by that commit.
