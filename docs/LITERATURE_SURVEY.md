# Literature Survey — LLM Inference Scheduling, Length Prediction & Hardware Modeling

This survey reviews foundational and recent systems and ML literature directly informing the Version 2 architecture and the **HARP-Batch** (*Hardware-Aware Risk-Adaptive Predictive Batching*) algorithm. Every reference, metric, and architectural claim below is verified from the cited publications and documentation.

---

## 1. Detailed Paper Reviews

### 1.1 Orca: A Distributed Serving System for Transformer-Based Generative Models
- **Publication Information:** Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun. *USENIX OSDI 2022*.
- **Verified Link:** https://www.usenix.org/conference/osdi22/presentation/yu
- **Problem Addressed:** Request-level batching forces short requests to wait for the longest sequence in a batch (head-of-line blocking) and prevents newly arrived requests from joining mid-generation.
- **Proposed Algorithm:** Iteration-level scheduling (continuous batching) where scheduling decisions happen at every single autoregressive forward pass, plus selective batching (tensor batching on linear layers, unbatched/per-sequence attention).
- **Architecture:** Distributed controller + worker engine across intra-layer and pipeline parallelism with separated control/tensor paths.
- **Dataset / Hardware / Baselines:** Synthetic / uniform trace workloads on NVIDIA A100 GPUs (GPT-3 up to 175B) compared against FasterTransformer.
- **Evaluation Metrics & Reported Results:** Up to **36.9×** throughput improvement at equivalent latency levels over FasterTransformer on GPT-3 175B.
- **Limitations:** Relies on contiguous per-request KV allocation (limits max batch size) and FCFS prefill-first scheduling without chunking or length awareness.
- **Relevance & Differences:** Foundation of our `continuous` baseline. Our original `adaptive` and proposed `HARP-Batch` retain iteration-level execution while adding paged KV blocks, chunked prefill, learned length ranking, and hardware-aware token budgeting.

---

### 1.2 vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention
- **Publication Information:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *ACM SOSP 2023* (`arXiv:2309.06180`).
- **Verified Link:** https://arxiv.org/abs/2309.06180
- **Problem Addressed:** Contiguous KV-cache pre-allocation causes 60–80% memory waste from internal/external fragmentation and worst-case length reservation.
- **Proposed Algorithm:** **PagedAttention** partitions KV caches into fixed-size non-contiguous blocks indexed via per-request block tables, enabling copy-on-write sharing and dynamic on-demand growth.
- **Architecture:** Centralized block manager + worker paged attention kernel + FCFS iteration-level scheduler.
- **Dataset / Hardware / Baselines:** ShareGPT and Alpaca traces on NVIDIA A100 GPUs (LLaMA-7B/13B/70B, OPT) vs FasterTransformer and Orca.
- **Evaluation Metrics & Reported Results:** **2×–4×** higher throughput than FasterTransformer and Orca at the same latency level; near-zero KV waste (<4% fragmentation).
- **Limitations:** Default v0 scheduling prioritizes whole prefills (causing decode ITL stalls) and uses FCFS without uncertainty-aware KV reservation.
- **Relevance & Differences:** Directly inspired `adaptbatch/kv_cache.py` and `PagedKVCache`. HARP-Batch extends `BlockManager` with adaptive quantile-based KV reservation while keeping vLLM as an external reference benchmark where supported.

---

### 1.3 Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference
- **Publication Information:** Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee. *USENIX OSDI 2024* (`arXiv:2403.02310`).
- **Verified Link:** https://www.usenix.org/conference/osdi24/presentation/agrawal
- **Problem Addressed:** Colocating compute-bound prefills and memory-bound decodes causes either generation stalls (prefill-prioritizing) or low throughput (decode-prioritizing).
- **Proposed Algorithm:** **Chunked-prefill** splits prompts into bounded chunks piggybacked onto decode steps under a fixed token budget aligned with arithmetic intensity slack.
- **Architecture:** Stall-free hybrid batch builder inside vLLM-like runtime, supporting uniform microbatches for pipeline/tensor parallelism.
- **Dataset / Hardware / Baselines:** ShareGPT, arXiv summarization, OpenChat on NVIDIA A100 GPUs (Mistral-7B, Yi-34B, Falcon-180B) vs vLLM and Orca.
- **Evaluation Metrics & Reported Results:** Up to **2.6×** serving capacity on Mistral-7B (1×A100), **3.7×** on Yi-34B (2×A100), and **6.9×** on Falcon-180B (8×A100) under strict TBT/TPOT SLOs.
- **Limitations:** Uses a static manually tuned token budget per deployment, which degrades when workload mix, context length, or GPU hardware changes (shown in our `e2_budget.csv`).
- **Relevance & Differences:** Basis of our `chunked` baseline. Original `adaptive` replaced the fixed budget with analytical roofline binary search; HARP-Batch improves it with learned residual step-latency correction and multi-objective SLO-risk scoring.

---

### 1.4 DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving
- **Publication Information:** Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang. *USENIX OSDI 2024* (`arXiv:2401.09670`).
- **Verified Link:** https://arxiv.org/abs/2401.09670
- **Problem Addressed:** Prefill and decode interfere when colocated, forcing sub-optimal parallelism and batching compromises between TTFT and TPOT.
- **Proposed Algorithm:** Physical disaggregation of prefill and decode onto separate GPU pools with bandwidth-aware placement and KV-cache transfer, optimizing **SLO goodput**.
- **Architecture:** Independent prefill cluster, KV transfer fabric (NVLink/RDMA), and decode cluster.
- **Dataset / Hardware / Baselines:** ShareGPT, Humaneval, LongBench on A100/H100 clusters vs vLLM and DeepSpeed-FastGen.
- **Evaluation Metrics & Reported Results:** Formalized **SLO goodput** metric; achieves up to **7.4×** higher request rate or much tighter TTFT/TPOT SLOs in multi-GPU deployments.
- **Limitations:** Requires multiple GPUs and high-speed interconnects to transfer KV caches; single-GPU deployments must colocate prefill and decode.
- **Relevance & Differences:** We adopt DistServe's SLO goodput definition (`adaptbatch/metrics.py`), while HARP-Batch targets single-GPU/colocated serving where chunked interleaving and risk-aware budgeting eliminate interference without multi-GPU KV transfer overhead.

---

### 1.5 Efficient LLM Scheduling by Learning to Rank (vLLM-LtR)
- **Publication Information:** Yichao Fu, Siqi Zhu, Runlong Su, Aurick Qiao, Ion Stoica, Hao Zhang. *arXiv:2408.15792* (2024).
- **Verified Link:** https://arxiv.org/abs/2408.15792
- **Problem Addressed:** Exact output token count regression is noisy, yet FCFS causes severe head-of-line blocking under mixed prompt/output lengths.
- **Proposed Algorithm:** Predict **relative output-length ranks** of queued prompts using a small auxiliary encoder (OPT-125M) trained with **ListMLE** ranking loss; schedule shortest-ranked-first with waiting-time promotion to prevent starvation.
- **Architecture:** Asynchronous predictor sidecar integrated into vLLM scheduler (`hao-ai-lab/vllm-ltr`).
- **Dataset / Hardware / Baselines:** LMSYS-Chat-1M, ShareGPT, Alpaca, Google-NQ on A100 GPUs vs FCFS vLLM and exact-length regression baselines.
- **Evaluation Metrics & Reported Results:** Evaluated via **Kendall's tau** rank correlation and serving latency; achieves **2.8× lower latency** on interactive chat and **6.5× higher throughput** on synthetic data generation.
- **Limitations:** Ranking alone does not calibrate KV-cache block reservation quantiles or dynamically size prefill chunk budgets per step.
- **Relevance & Differences:** Original `adaptive` used task-level EMA (`OutputLengthPredictor`); HARP-Batch adopts pairwise/listwise semantic ranking from prompts AND pairs it with calibrated quantiles for memory reservation.

---

### 1.6 PARS: Ranking Before Serving — Low-Latency LLM Serving via Pairwise Learning-to-Rank
- **Publication Information:** Yiheng Tao, Yihe Zhang, Matthew T. Dearing, Xin Wang, Yuping Fan, Michael E. Papka, Zhiling Lan. *arXiv:2510.03243* (2025).
- **Verified Link:** https://arxiv.org/abs/2510.03243
- **Problem Addressed:** Reasoning and diverse chat/code/math workloads exhibit extreme output-length variance, worsening HOL blocking in FCFS vLLM.
- **Proposed Algorithm:** **Pairwise learning-to-rank** with margin ranking loss on prompt embeddings to approximate SJF ordering with minimal runtime overhead and cross-model transfer.
- **Architecture:** Prompt-aware queue ranker integrated into vLLM.
- **Dataset / Hardware / Baselines:** Chat, math, and code workloads vs FCFS and point-regression schedulers.
- **Evaluation Metrics & Reported Results:** Substantial latency reductions with low ranking inference overhead and strong cross-model generalization without per-model retraining.
- **Limitations:** Focuses on queue ordering rather than joint chunk-budget optimization and residual hardware step-time modeling.
- **Relevance & Differences:** Informs our pairwise margin-ranking head in the multi-head semantic predictor (`01_Output_Length_Prediction.ipynb`) and priority scoring in HARP-Batch.

---

### 1.7 Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions (TIE)
- **Publication Information:** Haoyu Zheng, Yongqiang Zhang, Fangcheng Fu, Xiaokai Zhou, Hao Luo, Hongchao Zhu, Yuanyuan Zhu, Hao Wang, Xiao Yan, Jiawei Jiang. *ICML / PMLR Vol. 306* (2026).
- **Verified Link:** https://proceedings.mlr.press/v306/zheng26ae.html
- **Problem Addressed:** Point estimates in SJF ignore stochastic EOS sampling and heavy-tailed output lengths, causing misprediction-induced HOL blocking and KV thrashing.
- **Proposed Algorithm:** Models output length distributions as heavy-tailed **log-t** distributions and schedules using **Tail Inflated Expectation (TIE)** to penalize high-variance long-tail risk.
- **Architecture:** Distribution-predicting encoder feeding TIE priority scores into an iteration-level scheduler.
- **Dataset / Hardware / Baselines:** Multi-domain chat/generation benchmarks vs point-estimate SJF and FCFS.
- **Evaluation Metrics & Reported Results:** Up to **2.31×** lower per-token latency in online serving and **1.42×** higher throughput in offline workloads.
- **Limitations:** Does not explicitly incorporate learned hardware residual step-time prediction or adaptive prefill chunk sizing.
- **Relevance & Differences:** Directly motivates HARP-Batch's **calibrated uncertainty & quantile prediction** (`q10`, `q50`, `q90`) used both in risk-adjusted job scoring and adaptive KV-cache block reservation.

---

### 1.8 Beyond Prediction: Tail-Aware Scheduling for LLM Inference
- **Publication Information:** Yueying Li, Yuanfan Chen, Jiayang Chen, Esha Choukse, Haoran Qiu, G. Edward Suh, Rodrigo Fonseca, Ziv Scully, Udit Gupta. *ICML / PMLR Vol. 306* (2026).
- **Verified Link:** https://proceedings.mlr.press/v306/li26n.html
- **Problem Addressed:** Prediction-driven SJF/SRPT is fragile under workload distribution shifts and still fails to optimize $P_{90}$–$P_{99}$ tail latencies even with an oracle length predictor.
- **Proposed Algorithm:** **Prediction-free, distribution-aware** scheduling using soft $\gamma$-parameterized priority boosting combined with cache-aware preemption across mixed workloads.
- **Architecture:** Queue- and cache-aware scheduler without prompt-text ML predictors.
- **Dataset / Hardware / Baselines:** Production Azure traces (chat + reasoning) vs SRPT (even with oracle lengths) and FCFS.
- **Evaluation Metrics & Reported Results:** Reduces **$P_{99}$ total latency by 35%–50%** vs oracle-SRPT and **TTFT by 34%–47%** across diverse workload mixes.
- **Limitations:** Ignores available semantic prompt signals when distribution is stationary/predictable.
- **Relevance & Differences:** Crucial scientific counterpoint! Prompts us to include a **prediction-free tail-aware baseline / ablation** and **strong request aging + uncertainty fallback** in HARP-Batch so performance degrades gracefully under OOD shifts.

---

### 1.9 DRLServe: Adaptive Prefill Chunking with Deep Reinforcement Learning for LLM Inference
- **Publication Information:** *ECAI 2025 / Frontiers in Artificial Intelligence and Applications (FAIA)*, DOI: `10.3233/FAIA250867`.
- **Verified Link:** https://doi.org/10.3233/FAIA250867
- **Problem Addressed:** Static chunk sizes in Sarathi-Serve fail to adapt to dynamic concurrent load, degrading TTFT or Time-Between-Tokens (TBT).
- **Proposed Algorithm:** **RAPC** framework + **TAPPO** deep reinforcement learning framing chunk-size selection as an MDP balancing TTFT and TBT constraints.
- **Dataset / Hardware / Baselines:** Concurrent serving benchmarks vs static chunked prefill.
- **Evaluation Metrics & Reported Results:** Up to **50.9% shorter TTFT**, **64.6% lower mean TBT**, and **99.0% lower TBT variance**.
- **Limitations:** RL policies risk unsafe/unstable actions under unseen regimes and incur training/rollout overhead compared to constrained analytical-residual controllers.
- **Relevance & Differences:** Inspires our optional bounded RL policy extension (`rl_policy.py`) evaluated in simulation against deterministic HARP-Batch and AIMD.

---

### 1.10 Vidur: A Large-Scale Simulation Framework for LLM Inference
- **Publication Information:** Amey Agrawal, Nitin Kedia, Jayashree Mohan, Ashish Panwar, Nipun Kwatra, Bhargav S. Gulavani, Ramachandran Ramjee, Alexey Tumanov. *MLSys 2024* (`arXiv:2405.05465`).
- **Verified Link:** https://arxiv.org/abs/2405.05465
- **Problem Addressed:** Exploring LLM deployment configurations (parallelism, batching, hardware) on real GPU clusters is prohibitively expensive.
- **Proposed Algorithm:** Hybrid operator-level GPU profiling + ML predictive latency modeling (`Vidur-Search`) inside an event simulator.
- **Dataset / Hardware / Baselines:** LLaMA2-70B, CodeLlama, InternLM across A100/H100 vs physical GPU runs.
- **Evaluation Metrics & Reported Results:** Predicts request latency and TTFT within **<5%–9% error** compared to real execution, finding optimal configs in ~1 CPU hour.
- **Limitations:** Offline simulation framework rather than an online adaptive runtime scheduler.
- **Relevance & Differences:** Our `adaptbatch/engine.py` + `cost_model.py` already follow a similar philosophy at the iteration level; our **residual latency model** bridges analytical roofline equations and real GPU profiling just as Vidur bridges operator models with profiled measurements.

---

### 1.11 BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems
- **Publication Information:** Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Tang, Rui Guo, Xin Wang, Qiang Wang, et al. *arXiv:2401.17644* (2024).
- **Verified Link:** https://arxiv.org/abs/2401.17644
- **Problem Addressed:** Synthetic Poisson workloads miss real-world burstiness, multi-turn conversation dynamics, and prompt-response correlations seen in production LLM services.
- **Proposed Algorithm / Artifact:** Open-source trace suite (>10M traces from regional Azure OpenAI GPT-3.5/GPT-4 deployments) + trace-driven burst generator (`HPMLL/BurstGPT`).
- **Relevance & Differences:** Guides our workload replay (`BurstGPT`-style bursty bimodal arrivals in `adaptbatch/workload.py` & `datasets/`) while explicitly noting that public traces provide arrival/length patterns, *not* ground-truth latency labels for our specific GPU.

---

### 1.12 Google Research: Efficiently Scaling Transformer Inference
- **Publication Information:** Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Jonathan Heek, Kefan Xiao, Shivani Agrawal, Jeff Dean. *MLSys 2023* (`arXiv:2211.05102`, Outstanding Paper Award).
- **Verified Link:** https://arxiv.org/abs/2211.05102
- **Problem Addressed:** Understanding compute vs memory-bandwidth rooflines for prefill and decode on large Transformers (PaLM 540B).
- **Proposed Algorithm:** Analytical roofline/sharding performance model + Multi-Query Attention (MQA) + multi-dimensional partitioning.
- **Hardware / Reported Results:** TPU v4 pods; **76% prefill MFU**, **29 ms/token** decode with INT8, **32×** larger context via MQA.
- **Relevance & Differences:** Forms the theoretical roofline foundation of `adaptbatch/cost_model.py` (`compute` vs `memory` crossover knee).

---

### 1.13 NeuSight & S3 (Hardware Transfer Modeling & Bucketed Output Prediction)
- **NeuSight** (*arXiv:2411.01696*, tile-based ML utilization bounded by roofline laws): Demonstrates that ML predictors bounded by hardware rooflines generalize across unseen GPUs (e.g., transferring to H100), directly motivating our **residual log-ratio latency predictor** (`roofline × exp(residual)`).
- **$S^3$** (*NeurIPS 2023*, Jin et al., `arXiv:2306.04199`): Uses DistilBERT to bucket output lengths and replace worst-case KV allocation with predicted memory allocation + preemption supervisor, achieving up to **6.49× throughput**. HARP-Batch improves on $S^3$ by using **continuous quantile intervals** rather than hard buckets and combining memory reservation with adaptive chunked prefill.

---

## 2. Research Comparison Matrix

| System / Paper | Chunked Prefill | Dynamic Budget | Semantic Length Pred. | Ranking (SJF/LtR) | Uncertainty / Quantiles | Learned HW Latency | KV Reserve Policy | Target Setting |
|---|---|---|---|---|---|---|---|---|
| **Orca** (OSDI'22) | No | No | No | No (FCFS) | No | No | Contiguous | Distributed |
| **vLLM** (SOSP'23) | Optional | Static | No | No (FCFS) | No | No | Watermark | Single/Multi GPU |
| **Sarathi-Serve** (OSDI'24) | Yes | Static | No | No (FCFS) | No | No | Watermark | Single/Multi GPU |
| **DistServe** (OSDI'24) | Disaggregated | N/A | No | No | No | Analytical | Disaggregated | Multi-GPU |
| **S3** (NeurIPS'23) | No | No | DistilBERT buckets | First-fit | Mispred supervisor | No | Predicted exact | Single GPU |
| **vLLM-LtR** (2024) | vLLM default | Static | OPT-125M | ListMLE | No | No | Watermark | Single GPU |
| **PARS** (2025) | vLLM default | Static | Encoder | Pairwise margin | No | No | Watermark | Single GPU |
| **TIE** (ICML'26) | No | Static | Log-t dist. | TIE score | Yes (Log-t tail) | No | Wait/recompute | Single GPU |
| **Tail-Aware** (ICML'26) | Cache-aware | Static | Prediction-free | $\gamma$-boost | Distribution-free | No | Cache-aware | Single GPU |
| **DRLServe** (ECAI'25) | Yes | RL (TAPPO) | No | No | No | Implicit (MDP) | Watermark | Single GPU |
| **Original Adaptive** (v1) | Yes | Roofline knee | Task EMA only | Work-sec + aging | No | Analytical + EMA | Fixed 10% growth | Single GPU |
| **HARP-Batch (v2 Proposed)** | **Yes** | **Multi-obj bounded search** | **Multi-head encoder** | **Rank + aging** | **Conformal quantiles** | **Roofline × exp(residual)** | **Adaptive quantile reserve** | **Single GPU + Live Engine** |

---

## 3. Synthesis: Is the Proposed Contribution Defensible?

Combining a **calibrated roofline residual latency model**, **semantic output-length quantiles + relative ranking**, **uncertainty-aware adaptive KV-cache reservation**, and **SLO-constrained multi-objective candidate budget evaluation** addresses a genuine gap exposed by our own repository's Tesla T4 measurements (`results/gpu_combined_results.csv` and `results/gpu_full_300_requests.csv`):

1. **Why v1 degraded on real small-model T4 runs:** On GPT-2 (`124M`) on T4, step overhead (`~7 ms`) dominates small-batch FLOPs, and a simple linear roofline fit + scalar `correction` EMA under-predicts multi-sequence prefill/attention costs or over-chunks short prompts, pushing p99 TTFT from `28.66 ms` (`continuous`) up to `169.64 ms` (`adaptive`) at 30 req/s.
2. **Why prediction-only systems (LtR, PARS, S3) are incomplete:** Queue ordering alone cannot prevent decode stalls from unchunked prefills or adapt token budgets across different GPU compute-to-bandwidth ratios (`e2_budget.csv`).
3. **Why HARP-Batch is a coherent research hypothesis:** Treating step latency as `roofline(batch) × exp(residual_model(features))` keeps physical monotonicity while capturing real kernel/gather overheads; using calibrated quantiles (`q10, q50, q90`) guards KV reservation against heavy-tailed mispredictions without over-reserving idle blocks; and evaluating a small bounded set of candidate budgets under a unified TTFT/TPOT/fairness/preemption objective directly fixes the latency-vs-throughput oscillation of v1.

All claims remain hypotheses to be tested against the original 5 baselines and ablations in controlled experiments.
