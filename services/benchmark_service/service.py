"""Benchmark, Historical Comparison, Dataset Explorer, and Hardware Profiler Service."""
from __future__ import annotations

import copy
import csv
import json
import os
import platform
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

import numpy as np
import torch

from adaptbatch.cost_model import CostModel, GPUSpec, ModelSpec, ResidualLatencyModel
from adaptbatch.engine import SimExecutor, run as sim_run
from adaptbatch.gpu.executor import TorchExecutor
from adaptbatch.gpu.model import load_hf_gpt2, random_model, tiny_config
from adaptbatch.gpu.profile import profile as gpu_profile
from adaptbatch.kv_cache import BlockManager
from adaptbatch.live.types import ExecutionMode
from adaptbatch.metrics import SLO, summarize
from adaptbatch.schedulers import make_scheduler
from adaptbatch.workload import DEFAULT_MIX, TaskProfile, WorkloadConfig, generate
from services.common.storage import MetadataStore


class BenchmarkService:
    def __init__(self, store: MetadataStore, results_dir: str = "results", datasets_dir: str = "datasets"):
        self.store = store
        self.results_dir = results_dir
        self.datasets_dir = datasets_dir
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_profile: Optional[Dict[str, Any]] = None

    # ---- Historical archived CSVs (read-only!) ----------------------------
    def load_historical_results(self) -> Dict[str, Any]:
        files = {
            "e1_load_sweep": "e1_load_sweep.csv",
            "e2_budget": "e2_budget.csv",
            "e3_burst": "e3_burst.csv",
            "e4_ablation": "e4_ablation.csv",
            "gpu_combined_results": "gpu_combined_results.csv",
            "gpu_full_300_requests": "gpu_full_300_requests.csv",
            "real_gpt2_cuda_r8": "real_gpt2_cuda_r8.csv",
            "real_tiny_random_cpu_r50": "real_tiny-random_cpu_r50.csv",
            "real_tiny_random_cuda_r5": "real_tiny-random_cuda_r5.csv",
        }
        archived: Dict[str, Any] = {}
        for key, fn in files.items():
            p = os.path.join(self.results_dir, fn)
            if os.path.isfile(p):
                with open(p) as f:
                    archived[key] = {
                        "archived_historical": True,
                        "source_file": f"results/{fn}",
                        "execution_mode": (
                            ExecutionMode.DISCRETE_EVENT_SIMULATION.value
                            if fn.startswith("e")
                            else ExecutionMode.MEASURED_TRACE_REPLAY.value
                        ),
                        "rows": list(csv.DictReader(f)),
                    }
        # Also load any newly generated v2_*.csv files clearly marked as new
        v2_results: Dict[str, Any] = {}
        if os.path.isdir(self.results_dir):
            for fn in sorted(os.listdir(self.results_dir)):
                if fn.startswith("v2_") and fn.endswith(".csv"):
                    p = os.path.join(self.results_dir, fn)
                    with open(p) as f:
                        v2_results[fn[:-4]] = {
                            "archived_historical": False,
                            "source_file": f"results/{fn}",
                            "rows": list(csv.DictReader(f)),
                        }
        from adaptbatch.v3_results import college_runs
        return {"archived": archived, "v2": v2_results, "v3": college_runs(self.results_dir)}

    # ---- Controlled benchmark execution -----------------------------------
    def start_benchmark(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        job = {
            "id": exp_id,
            "status": "running",
            "progress": 0.0,
            "execution_mode": cfg.get("execution_mode", ExecutionMode.DISCRETE_EVENT_SIMULATION.value),
            "config": cfg,
            "rows": [],
            "error": None,
            "started_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[exp_id] = job
        th = threading.Thread(target=self._run_job, args=(exp_id, cfg), daemon=True)
        th.start()
        return job

    def get_job(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._jobs.get(exp_id))

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        stored = self.store.list_experiments(limit=30)
        seen = {j["id"] for j in jobs}
        for s in stored:
            if s["id"] not in seen:
                jobs.append({
                    "id": s["id"],
                    "status": s["status"],
                    "progress": 1.0,
                    "execution_mode": s["execution_mode"],
                    "config": s["config"],
                    "rows": s["rows"],
                    "created_at": s["created_at"],
                    "archived_historical": False,
                })
        return sorted(jobs, key=lambda x: str(x.get("started_at", x.get("created_at", ""))), reverse=True)

    def _run_job(self, exp_id: str, cfg: Dict[str, Any]) -> None:
        try:
            mode = cfg.get("execution_mode", ExecutionMode.DISCRETE_EVENT_SIMULATION.value)
            schedulers = cfg.get("schedulers", ["continuous", "chunked", "adaptive", "harp"])
            rate = float(cfg.get("rate", 4.5))
            num_requests = int(cfg.get("num_requests", 80))
            burstiness = float(cfg.get("burstiness", 1.0))
            seed = int(cfg.get("seed", 0))
            ttft_slo = float(cfg.get("ttft_slo", 2.0))
            tpot_slo = float(cfg.get("tpot_slo", 0.10))
            num_blocks = int(cfg.get("num_blocks", 2048))
            model_name = cfg.get("inference_model", "Llama-2-7B")
            hw_preset = cfg.get("hardware", "A100-40GB")

            slo = SLO(ttft_slo, tpot_slo)
            rows: List[Dict[str, Any]] = []

            if mode == ExecutionMode.MEASURED_TRACE_REPLAY.value:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                mdl = (
                    random_model(tiny_config(), device, dtype)
                    if model_name in ("tiny-random", "Llama-2-7B", "gpt2") and model_name == "tiny-random"
                    else load_hf_gpt2(model_name if model_name in ("gpt2", "distilgpt2") else "gpt2", device, dtype)
                )
                max_ctx = mdl.cfg.n_positions
                mix = {
                    "chat": TaskProfile(0.55, 40, 0.5, 16, 0.4),
                    "summarize": TaskProfile(0.25, 96, 0.3, 12, 0.3),
                    "code": TaskProfile(0.20, 48, 0.4, 24, 0.4),
                }
                reqs = generate(WorkloadConfig(
                    rate=rate,
                    num_requests=min(num_requests, 60),
                    seed=seed,
                    burstiness=burstiness,
                    mix=mix,
                    max_prompt=max_ctx // 2,
                    max_output=min(48, max_ctx // 2 - 8),
                    vocab_size=mdl.cfg.vocab_size,
                ))
                cost, _ = gpu_profile(mdl, device, dtype, reps=2)
                for idx, sname in enumerate(schedulers):
                    kv = BlockManager(min(num_blocks, 512), 16)
                    kw: Dict[str, Any] = {}
                    if sname in ("static", "dynamic"):
                        kw["max_new_tokens"] = 64
                    if sname in ("adaptive", "harp", "rl"):
                        kw.update(cost_model=cost, ttft_slo=ttft_slo, tpot_slo=tpot_slo)
                    ex = TorchExecutor(mdl, kv, device=device, dtype=dtype)
                    res = sim_run(make_scheduler(sname, kv, **kw), copy.deepcopy(reqs), ex)
                    row = summarize(res, slo)
                    row["execution_mode"] = mode
                    row["model"] = model_name
                    row["hardware"] = cost.gpu.name
                    row["archived_historical"] = False
                    rows.append(row)
                    with self._lock:
                        self._jobs[exp_id]["progress"] = (idx + 1) / max(1, len(schedulers))
            else:
                gpu = (
                    GPUSpec(name="L4-24GB", peak_flops=121e12, mem_bw=300e9, mem_bytes=24e9)
                    if hw_preset == "L4-24GB"
                    else GPUSpec()
                )
                mdl_spec = (
                    ModelSpec(name="TinyLlama-1.1B", n_params=1.1e9, n_layers=22, hidden=2048, n_kv_heads=4, head_dim=64)
                    if model_name == "TinyLlama-1.1B"
                    else ModelSpec()
                )
                cost = CostModel(gpu, mdl_spec)
                kv_blocks = min(num_blocks, cost.num_blocks(16)) if num_blocks else cost.num_blocks(16)
                reqs = generate(WorkloadConfig(
                    rate=rate,
                    num_requests=num_requests,
                    seed=seed,
                    burstiness=burstiness,
                    mix=DEFAULT_MIX,
                ))
                for idx, sname in enumerate(schedulers):
                    kv = BlockManager(max(64, kv_blocks), 16)
                    kw = {}
                    if sname in ("adaptive", "harp", "rl"):
                        kw.update(cost_model=cost, ttft_slo=ttft_slo, tpot_slo=tpot_slo)
                    elif sname == "chunked":
                        kw["token_budget"] = int(cfg.get("token_budget", 512))
                    res = sim_run(
                        make_scheduler(sname, kv, **kw),
                        copy.deepcopy(reqs),
                        SimExecutor(cost),
                        max_time=max(300.0, reqs[-1].arrival_time * 4),
                    )
                    row = summarize(res, slo)
                    row["execution_mode"] = ExecutionMode.DISCRETE_EVENT_SIMULATION.value
                    row["model"] = mdl_spec.name
                    row["hardware"] = gpu.name
                    row["archived_historical"] = False
                    rows.append(row)
                    with self._lock:
                        self._jobs[exp_id]["progress"] = (idx + 1) / max(1, len(schedulers))

            self.store.save_experiment(
                exp_id,
                execution_mode=mode,
                name=cfg.get("name", f"Benchmark ({', '.join(schedulers)})"),
                status="completed",
                config=cfg,
                rows=rows,
            )
            with self._lock:
                self._jobs[exp_id]["status"] = "completed"
                self._jobs[exp_id]["rows"] = rows
                self._jobs[exp_id]["progress"] = 1.0
                self._jobs[exp_id]["finished_at"] = time.time()
        except Exception as exc:
            with self._lock:
                self._jobs[exp_id]["status"] = "failed"
                self._jobs[exp_id]["error"] = str(exc)
                self._jobs[exp_id]["finished_at"] = time.time()

    # ---- Hardware Profiler ------------------------------------------------
    def hardware_info(self) -> Dict[str, Any]:
        cuda_avail = torch.cuda.is_available()
        mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        mem_gb = None
        try:
            import psutil
            mem_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        except Exception:
            pass
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else ("Apple Silicon MPS" if mps_avail else "CPU only")
        gpu_mem_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if cuda_avail
            else None
        )
        cal_path = os.path.join(self.results_dir, "calibration.json")
        cal_raw_path = os.path.join(self.results_dir, "calibration_raw.json")
        archived_cal = None
        archived_raw = None
        if os.path.isfile(cal_path):
            with open(cal_path) as f:
                archived_cal = json.load(f)
        if os.path.isfile(cal_raw_path):
            with open(cal_raw_path) as f:
                archived_raw = json.load(f)

        return {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "system_memory_gb": mem_gb,
            "cuda_available": cuda_avail,
            "mps_available": mps_avail,
            "device_name": gpu_name,
            "gpu_memory_gb": gpu_mem_gb,
            "precision": "float16" if cuda_avail else "float32",
            "latest_live_profile": self._last_profile,
            "archived_t4_calibration": archived_cal,
            "archived_t4_raw": archived_raw,
        }

    def run_hardware_profile(self, model_name: str = "tiny-random", reps: int = 3) -> Dict[str, Any]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        mdl = random_model(tiny_config(), device, dtype) if model_name == "tiny-random" else load_hf_gpt2(model_name, device, dtype)
        cm, fit = gpu_profile(mdl, device, dtype, reps=reps)

        # Fit an empirical residual latency model on the measured points to compare
        batches = [[(int(p), 0)] for p, _ in fit["prefill"]] + [[(1, int(c))] * int(n) for n, c, _ in fit["decode"]]
        measured = [float(t) for _, t in fit["prefill"]] + [float(t) for _, _, t in fit["decode"]]
        res_mdl = ResidualLatencyModel.fit_linear_residual(cm, batches, measured)
        res_preds = [res_mdl.predict_step(b)[0] for b in batches]

        points = []
        for idx, (p, t) in enumerate(fit["prefill"]):
            points.append({
                "kind": "prefill",
                "label": f"prefill={p}",
                "tokens": int(p),
                "n_seqs": 1,
                "ctx": 0,
                "measured_ms": round(t * 1000, 3),
                "analytical_ms": round(fit["pred_prefill"][idx] * 1000, 3),
                "residual_ms": round(res_preds[idx] * 1000, 3),
            })
        offset = len(fit["prefill"])
        for idx, (n, c, t) in enumerate(fit["decode"]):
            points.append({
                "kind": "decode",
                "label": f"n={n},ctx={c}",
                "tokens": int(n),
                "n_seqs": int(n),
                "ctx": int(c),
                "measured_ms": round(t * 1000, 3),
                "analytical_ms": round(fit["pred_decode"][idx] * 1000, 3),
                "residual_ms": round(res_preds[offset + idx] * 1000, 3),
            })

        result = {
            "timestamp": time.time(),
            "model": model_name,
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
            "gpu_name": cm.gpu.name,
            "effective_tflops": round(cm.gpu.peak_flops / 1e12, 4),
            "effective_bw_gbs": round(cm.gpu.mem_bw / 1e9, 2),
            "step_overhead_ms": round(cm.gpu.step_overhead * 1000, 3),
            "points": points,
        }
        self._last_profile = result
        return result

    @staticmethod
    def _compute_distribution(vals: np.ndarray, col: str) -> Dict[str, Any]:
        hist, edges = np.histogram(vals, bins=min(10, max(3, int(np.sqrt(vals.size)))))
        return {
            "column": col,
            "min": float(vals.min()),
            "median": float(np.median(vals)),
            "p90": float(np.percentile(vals, 90)),
            "max": float(vals.max()),
            "bins": [
                {"range": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "count": int(hist[i])}
                for i in range(len(hist))
            ],
        }

    # ---- Dataset Explorer -------------------------------------------------
    def list_datasets(self) -> Dict[str, Any]:
        manifest_path = os.path.join(self.datasets_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path) as f:
                manifest = json.load(f)
        else:
            manifest = {"version": "2.0.0", "datasets": []}

        enriched = []
        for ds in manifest.get("datasets", []):
            item = dict(ds)
            fp = ds.get("file_path")
            if fp and os.path.isfile(fp) and fp.endswith(".parquet"):
                try:
                    import pandas as pd
                    df = pd.read_parquet(fp)
                    item["num_samples"] = int(len(df))
                    item["columns"] = [str(c) for c in df.columns]
                    preview_df = df.head(15).copy()
                    for col in preview_df.columns:
                        preview_df[col] = preview_df[col].astype(str).str.slice(0, 240)
                    item["preview"] = preview_df.to_dict(orient="records")
                    for col in ("response_tokens", "prompt_tokens", "measured_step_s"):
                        if col in df.columns:
                            vals = df[col].dropna().to_numpy(dtype=float)
                            if vals.size:
                                item["distribution"] = self._compute_distribution(vals, col)
                                break
                    if "split" in df.columns:
                        item["splits"] = {str(k): int(v) for k, v in df["split"].value_counts().items()}
                except Exception:
                    item["preview"] = []
            elif fp and os.path.isfile(fp):
                with open(fp) as f:
                    rows = list(csv.DictReader(f))
                item["num_samples"] = len(rows)
                item["columns"] = list(rows[0].keys()) if rows else []
                item["preview"] = rows[:15]
                for col in ("response_tokens", "prompt_tokens", "measured_step_s"):
                    if rows and col in rows[0]:
                        vals = np.array([float(r[col]) for r in rows if r.get(col) not in ("", None)])
                        if vals.size:
                            item["distribution"] = self._compute_distribution(vals, col)
                            break
                if rows and "split" in rows[0]:
                    splits: Dict[str, int] = {}
                    for r in rows:
                        splits[r["split"]] = splits.get(r["split"], 0) + 1
                    item["splits"] = splits
            else:
                item["preview"] = []
            enriched.append(item)
        return {"version": manifest.get("version", "2.0.0"), "datasets": enriched}
