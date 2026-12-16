# HARP-Batch Algorithm Specification

**Name:** HARP-Batch (*Hardware-Aware Risk-Adaptive Predictive Batching*)  
**Implementation:** `adaptbatch/schedulers/harp.py` (`HARPBatchScheduler`, registered as `"harp"`)

---

## 1. Motivation & Intuition

`AdaptiveScheduler` (v1) binary-searches for a single compute-equals-memory prefill knee and applies a task-only EMA length predictor with a static 10% KV reserve. HARP-Batch upgrades each layer while preserving a deterministic fallback to `AdaptiveScheduler`:

1. **Semantic + Uncertainty-Aware Length Estimation:** Uses `PredictionOutput(expected, median, q10, q50, q90, rank_score, uncertainty)` (falling back gracefully to task EMA + analytical uncertainty when no semantic artifact is loaded).
2. **Hardware-Aware Residual Step-Time Prediction:** Computes $\hat{t}_{\text{step}}(B) = t_{\text{roofline}}(B) \cdot \exp(\text{clip}(r_\theta(x), -1.5, 1.5)) \cdot c_{\text{online}}$, preserving nonnegativity and physical monotonicity.
3. **Risk-Aware Adaptive KV Reservation:** Reserves blocks dynamically from the upper prediction quantile $(q_{90} - q_{50})$ of active requests, scaled by current KV utilization and recent preemption rate.
4. **Side-Effect-Free Bounded Candidate Budget Search:** Evaluates a compact candidate set of prefill budgets (latency-mode single-prompt completion, roofline knee, conservative half-knee, catch-up budget, and full remaining waiting budget when feasible) without mutating `BlockManager` or `Request` state, scoring each candidate via a normalized multi-objective cost function.

---

## 2. Step-by-Step Scheduling Loop

At iteration $k$ at time $t$:

1. **Read State:** Inspect `waiting` and `running` queues, available KV blocks `kv.num_free`, and current utilization `u = kv.utilization`.
2. **Ensure Decode Progress:** Just like `ChunkedPrefillScheduler`, running decode requests get priority for 1-token progression. If KV blocks are exhausted, select victim via **risk-adjusted remaining work** (longest upper-quantile remaining work, avoiding evicting requests close to completion or already repeatedly preempted).
3. **Priority Ordering of Waiting Requests:**
   $$\text{priority\_score}(r) = w_{\text{rank}} \cdot \tilde{W}_{\text{risk}}(r) - w_{\text{age}} \cdot (t - t_{\text{arr}}(r)) - w_{\text{slo}} \cdot \text{slack\_urgency}(r)$$
   where $\tilde{W}_{\text{risk}}(r) = (\text{prefill\_iters}(r) + (q_{50}(r) + \beta_{\text{unc}} (q_{90}(r) - q_{50}(r)))) \cdot \hat{t}_{\text{step}}$.
4. **Adaptive KV Reserve:**
   $$R_{\text{blocks}} = W_{\text{watermark}} + \left\lfloor \alpha(u, p_{\text{recent}}) \sum_{r \in \text{running}} \Delta\text{blocks}_{q_{\text{eff}}}(r) \right\rfloor$$
   where $\alpha$ tightens under elevated recent preemption rates and relaxes when KV utilization is low (`< 0.4`) so the GPU never sits needlessly idle.
5. **Candidate Budget Generation:**
   Let $d = |\text{decodes}|$ and $p_{\text{knee}}$ be the roofline-residual knee prefill tokens. Generate unique feasible prefill budgets:
   - $0$ (decode-only, if $d > 0$ and severe TPOT/KV risk)
   - $\max(1, p_{\text{knee}} // 2)$ (conservative)
   - $p_{\text{knee}}$ (roofline knee)
   - $p_{\text{slo}}$ (largest chunk keeping $\hat{t}_{\text{step}} \le \text{latency\_frac} \cdot \text{TPOT}_{\text{SLO}}$)
   - $p_{\text{drain}}$ (total pending tokens of top waiting/partial-prefill requests up to `max_budget`, when KV headroom is safe and `waiting` is small — prevents unnecessary multi-step over-chunking on light/medium GPU runs).
6. **Side-Effect-Free Candidate Simulation:** Construct a lightweight `CandidatePlan` (tracking only `free_blocks - block_deltas`, total tokens, prefill tokens, decode count, newly started requests, and oldest waiting age) without mutating `self.kv` or `Request`.
7. **Normalized Multi-Objective Scoring (minimize cost):**
   $$J(C) = w_{\text{ttft}} R_{\text{TTFT}}(C) + w_{\text{tpot}} R_{\text{TPOT}}(C) + w_{\text{kv}} P_{\text{KV}}(C) + w_{\text{pre}} P_{\text{preempt}}(C) - w_{\text{prog}} G_{\text{progress}}(C) + w_{\text{unc}} U(C) - w_{\text{fair}} F_{\text{aging}}(C)$$
   where each term is normalized to $[0, 1+]$ relative to SLO targets (`ttft_slo`, `tpot_slo`) and KV capacity. Hard constraints (KV capacity, `max_num_seqs`, `max_model_len`, `min/max_budget`) immediately reject infeasible candidates.
8. **Execution & Feedback:** Execute the winning candidate's batch, emit an explainable `SchedulingDecision` (selected budget, candidate scores, mode, KV reserve, reason), observe measured `step_time`, update `ResidualLatencyModel` online calibration, and record EMA preemption/SLO telemetry.
9. **Deterministic Fallback:** If candidate evaluation encounters an unexpected state or zero valid non-empty candidates despite admissible work, fall back cleanly to `AdaptiveScheduler` logic.
