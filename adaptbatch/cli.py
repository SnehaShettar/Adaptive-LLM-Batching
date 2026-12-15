"""Command-line entry point for Adaptive LLM Batching & AdaptiveBatch Studio.

Preserves original simulation commands:
    python -m adaptbatch.cli simulate --scheduler adaptive --rate 4.5
    python -m adaptbatch.cli compare  --rate 4.5

Adds Version 2 live serving, Rich terminal monitoring, model import, and profiling:
    python -m adaptbatch.cli serve --model distilgpt2 --scheduler harp --port 8000
    python -m adaptbatch.cli bench-concurrent --model tiny-random --scheduler harp
    python -m adaptbatch.cli monitor --url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
import urllib.request

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from .cost_model import default_cost_model
from .engine import SimExecutor, run
from .kv_cache import BlockManager
from .metrics import SLO, by_task, format_table, summarize
from .schedulers import REGISTRY, make_scheduler
from .workload import WorkloadConfig, generate
from .workload import summarize as wl_summary

console = Console()


def _sim(name, reqs, cost, block_size, **kw):
    kv = BlockManager(cost.num_blocks(block_size), block_size)
    sched = make_scheduler(name, kv, **kw)
    return run(sched, copy.deepcopy(reqs), SimExecutor(cost), max_time=reqs[-1].arrival_time * 4)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _cmd_serve(args) -> None:
    import uvicorn

    os.environ["ADAPTBATCH_MODEL_ID"] = args.model
    os.environ["ADAPTBATCH_SCHEDULER"] = args.scheduler
    os.environ["ADAPTBATCH_NUM_BLOCKS"] = str(args.num_blocks)
    console.print(
        Panel.fit(
            f"[bold teal]AdaptiveBatch Studio Server[/]\n"
            f"Mode: [bold green]LIVE WALL-CLOCK INFERENCE[/]\n"
            f"Model: [cyan]{args.model}[/] · Policy: [magenta]{args.scheduler}[/] · "
            f"KV blocks: {args.num_blocks} · Port: {args.port}",
            title="Starting Gateway & Worker",
        )
    )
    uvicorn.run("services.gateway.app:app", host=args.host, port=args.port, log_level="info")


def _cmd_submit(args) -> None:
    if args.url:
        res = _http_json(
            f"{args.url.rstrip('/')}/api/v1/inference/submit",
            method="POST",
            payload={
                "prompt_text": args.prompt,
                "task": args.task,
                "max_output_tokens": args.max_tokens,
            },
        )
        req_id = res["req_id"]
        console.print(f"[cyan]Submitted req #{req_id}[/] (corr={res['correlation_id']})")
        while True:
            cur = _http_json(f"{args.url.rstrip('/')}/api/v1/inference/requests/{req_id}")
            if cur["state"] == "finished":
                console.print(Panel(cur["generated_text"], title=f"req #{req_id} ({cur['num_generated']} tok)"))
                break
            time.sleep(0.15)
        return

    # Local standalone live-engine run sharing exact EventBus sequence
    from .live.engine import LiveServingEngine
    from .live.types import LiveRequestSpec

    eng = LiveServingEngine(model_id=args.model, scheduler_name=args.scheduler, num_blocks=args.num_blocks)
    unsub = eng.event_bus.subscribe_sync(
        lambda ev: console.print(f"[dim]{ev.service:>10}[/] [bold teal]{ev.event_type:<28}[/] {ev.message}")
    )
    eng.start()
    try:
        rec = eng.submit(LiveRequestSpec(prompt_text=args.prompt, task=args.task, max_output_tokens=args.max_tokens))
        while rec.request.finish_time is None:
            time.sleep(0.05)
        console.print(Panel(rec.generated_text, title=f"Output ({rec.request.num_generated} tokens)"))
    finally:
        unsub()
        eng.stop()


def _cmd_bench_concurrent(args) -> None:
    from .live.engine import LiveServingEngine
    from .live.types import LiveRequestSpec

    prompts = [
        ("chat", "Explain paged KV caching in LLM serving:"),
        ("code", "def binary_search(arr, target):"),
        ("summarize", "Summarize why chunked prefill reduces decode tail latency:"),
        ("chat", "What is the roofline compute-to-memory knee?"),
    ]
    eng = LiveServingEngine(model_id=args.model, scheduler_name=args.scheduler, num_blocks=args.num_blocks)
    unsub = eng.event_bus.subscribe_sync(
        lambda ev: console.print(
            f"[dim]i={ev.iteration or '-':>3} r={ev.req_id or '-':>2}[/] "
            f"[bold cyan]{ev.event_type:<28}[/] {ev.message}"
        )
    )
    eng.start()
    try:
        recs = []
        for idx in range(args.count):
            t, p = prompts[idx % len(prompts)]
            recs.append(eng.submit(LiveRequestSpec(prompt_text=p, task=t, max_output_tokens=args.max_tokens)))
        while any(r.request.finish_time is None for r in recs):
            time.sleep(0.05)
        st = eng.status()
        tbl = Table(title=f"Live Concurrent Run ({st['execution_mode']} | {st['scheduler']} | {st['model_id']})")
        for col in ("req_id", "task", "prompt_len", "num_generated", "pred", "ttft_ms", "tpot_ms", "preempts"):
            tbl.add_column(col)
        for r in recs:
            s = r.to_summary()
            tbl.add_row(
                str(s["req_id"]), s["task"], str(s["prompt_len"]), str(s["num_generated"]),
                f"{(s['predicted_output_len'] or 0):.1f}",
                f"{(s['ttft_s'] or 0)*1000:.1f}", f"{(s['tpot_s'] or 0)*1000:.1f}",
                str(s["num_preemptions"]),
            )
        console.print(tbl)
    finally:
        unsub()
        eng.stop()


def _cmd_monitor(args) -> None:
    base = args.url.rstrip("/")

    def render():
        st = _http_json(f"{base}/api/v1/status")
        snap = _http_json(f"{base}/api/v1/scheduler/snapshot")
        logs = _http_json(f"{base}/api/v1/logs?limit=10")["events"]
        tbl = Table(title=f"AdaptiveBatch Monitor — {st['execution_mode']} | {st['scheduler']} | {st['model_id']}")
        tbl.add_column("Metric")
        tbl.add_column("Value")
        tbl.add_row("Active / Waiting / Done", f"{st['active_requests']} / {st['waiting_requests']} / {st['completed_requests']}")
        tbl.add_row("Throughput / Goodput", f"{st['output_tokens_per_s']} tok/s | {st['slo_goodput_req_s']} req/s")
        tbl.add_row("KV Blocks (used/total)", f"{st['kv_used_blocks']}/{st['kv_total_blocks']} ({st['kv_utilization']*100:.1f}%)")
        dec = st.get("latest_decision") or {}
        tbl.add_row("Last Budget / Mode", f"{dec.get('selected_budget', '-')} ({dec.get('controller_mode', '-')})")
        tbl.add_row("Waiting Queue", str([w["req_id"] for w in snap.get("waiting", [])]))
        tbl.add_row("Running Batch", str([r["req_id"] for r in snap.get("running", [])]))
        for ev in logs[-5:]:
            tbl.add_row(ev["event_type"], ev["message"][:90])
        return tbl

    with Live(render(), refresh_per_second=2, console=console) as live:
        end = time.time() + args.seconds
        while time.time() < end:
            time.sleep(0.5)
            live.update(render())


def _cmd_budgets(args) -> None:
    snap = _http_json(f"{args.url.rstrip('/')}/api/v1/scheduler/snapshot")
    tbl = Table(title="Adaptive Token Budget History")
    for col in ("iter", "mode", "budget", "knee", "prefill", "decode", "pred_ms", "meas_ms"):
        tbl.add_column(col)
    for d in snap.get("decisions", [])[-20:]:
        tbl.add_row(
            str(d["iteration"]), d["controller_mode"], str(d["selected_budget"]),
            str(d["roofline_knee_tokens"]), str(d["prefill_tokens"]), str(d["decode_tokens"]),
            f"{d['predicted_step_s']*1000:.2f}", f"{d['measured_step_s']*1000:.2f}",
        )
    console.print(tbl)


def _cmd_kv_view(args) -> None:
    kv = _http_json(f"{args.url.rstrip('/')}/api/v1/kv-cache")
    console.print(Panel(
        f"Total: {kv['num_blocks']} blocks (x{kv['block_size']} tok) | Used: {kv['num_used']} | "
        f"Free: {kv['num_free']} | Reserved: {kv['reserved_blocks']} | Preemptions: {kv['total_preemptions']}\n"
        f"Active tables: {kv['tables']}",
        title="KV-Cache Logical Allocation",
    ))


def _cmd_import_model(args) -> None:
    from .registry import ModelRegistry

    reg = ModelRegistry()
    res = reg.import_artifact(args.path, activate=args.activate)
    console.print(f"[green]Imported {res['manifest']['model_id']}[/] -> {res['path']} (activated={args.activate})")


def _cmd_profile_hw(args) -> None:
    from services.benchmark_service import BenchmarkService
    from services.common import MetadataStore

    svc = BenchmarkService(MetadataStore())
    res = svc.run_hardware_profile(model_name=args.model, reps=args.reps)
    tbl = Table(title=f"Hardware Profile ({res['gpu_name']} · {res['device']} · {res['dtype']})")
    for col in ("kind", "label", "measured_ms", "analytical_ms", "residual_ms"):
        tbl.add_column(col)
    for p in res["points"]:
        tbl.add_row(p["kind"], p["label"], str(p["measured_ms"]), str(p["analytical_ms"]), str(p["residual_ms"]))
    console.print(tbl)


def _cmd_compare_live(args) -> None:
    from .gpu.model import load_hf_gpt2, random_model, tiny_config
    from .gpu.executor import TorchExecutor
    from .gpu.profile import profile as gpu_profile
    from .workload import TaskProfile
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    mdl = random_model(tiny_config(), dev, dt) if args.model == "tiny-random" else load_hf_gpt2(args.model, dev, dt)
    mix = {
        "chat": TaskProfile(0.55, 40, 0.5, 14, 0.4),
        "summarize": TaskProfile(0.25, 80, 0.3, 10, 0.3),
        "code": TaskProfile(0.20, 48, 0.4, 20, 0.4),
    }
    reqs = generate(WorkloadConfig(rate=args.rate, num_requests=args.num_requests, seed=args.seed, mix=mix, vocab_size=mdl.cfg.vocab_size))
    cost, _ = gpu_profile(mdl, dev, dt, reps=2)
    rows = []
    for name in ("continuous", "chunked", "adaptive", "harp"):
        kv = BlockManager(args.num_blocks, 16)
        kw = {"cost_model": cost} if name in ("adaptive", "harp") else {}
        res = run(make_scheduler(name, kv, **kw), copy.deepcopy(reqs), TorchExecutor(mdl, kv, device=dev, dtype=dt))
        rows.append(summarize(res, SLO()))
    console.print(f"[bold sky]Execution mode: measured_trace_replay | model={args.model} | device={dev}[/]")
    print(format_table(rows))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="adaptbatch")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for cmd in ("simulate", "compare"):
        p = sub.add_parser(cmd)
        p.add_argument("--rate", type=float, default=4.0, help="requests per second")
        p.add_argument("--duration", type=float, default=300.0)
        p.add_argument("--burstiness", type=float, default=1.0, help="CV of inter-arrivals")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--block-size", type=int, default=16)
        p.add_argument("--ttft-slo", type=float, default=2.0)
        p.add_argument("--tpot-slo", type=float, default=0.10)
        if cmd == "simulate":
            p.add_argument("--scheduler", choices=sorted(REGISTRY), default="adaptive")
            p.add_argument("--token-budget", type=int, default=None)

    p_srv = sub.add_parser("serve", help="Start live inference API server")
    p_srv.add_argument("--model", default="tiny-random")
    p_srv.add_argument("--scheduler", choices=sorted(REGISTRY), default="harp")
    p_srv.add_argument("--num-blocks", type=int, default=256)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    p_sub = sub.add_parser("submit", help="Submit a prompt for live execution")
    p_sub.add_argument("--prompt", required=True)
    p_sub.add_argument("--task", default="chat")
    p_sub.add_argument("--max-tokens", type=int, default=32)
    p_sub.add_argument("--model", default="tiny-random")
    p_sub.add_argument("--scheduler", choices=sorted(REGISTRY), default="harp")
    p_sub.add_argument("--num-blocks", type=int, default=256)
    p_sub.add_argument("--url", default=None, help="Running server URL (omit for local worker)")

    p_bc = sub.add_parser("bench-concurrent", help="Submit concurrent requests and show live events")
    p_bc.add_argument("--model", default="tiny-random")
    p_bc.add_argument("--scheduler", choices=sorted(REGISTRY), default="harp")
    p_bc.add_argument("--count", type=int, default=4)
    p_bc.add_argument("--max-tokens", type=int, default=16)
    p_bc.add_argument("--num-blocks", type=int, default=256)

    p_mon = sub.add_parser("monitor", help="Live terminal monitor for running server")
    p_mon.add_argument("--url", default="http://127.0.0.1:8000")
    p_mon.add_argument("--seconds", type=int, default=20)

    p_bud = sub.add_parser("budgets", help="Inspect adaptive token budgets")
    p_bud.add_argument("--url", default="http://127.0.0.1:8000")

    p_kv = sub.add_parser("kv-view", help="View KV-cache allocation")
    p_kv.add_argument("--url", default="http://127.0.0.1:8000")

    p_imp = sub.add_parser("import-model", help="Validate and import a trained predictor artifact")
    p_imp.add_argument("--path", required=True)
    p_imp.add_argument("--activate", action="store_true")

    p_prof = sub.add_parser("profile-hw", help="Profile hardware and fit residual latency")
    p_prof.add_argument("--model", default="tiny-random")
    p_prof.add_argument("--reps", type=int, default=3)

    p_cmp = sub.add_parser("compare-live", help="Measured trace replay comparison")
    p_cmp.add_argument("--model", default="tiny-random")
    p_cmp.add_argument("--rate", type=float, default=10.0)
    p_cmp.add_argument("--num-requests", type=int, default=16)
    p_cmp.add_argument("--num-blocks", type=int, default=256)
    p_cmp.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)

    if args.cmd in ("simulate", "compare"):
        cost = default_cost_model()
        reqs = generate(WorkloadConfig(rate=args.rate, duration=args.duration,
                                       burstiness=args.burstiness, seed=args.seed))
        slo = SLO(args.ttft_slo, args.tpot_slo)
        print(f"Execution mode: discrete_event_simulation | GPU {cost.gpu.name} | model {cost.model.name} | "
              f"KV capacity {cost.kv_capacity_tokens():,} tokens")
        print("workload:", {k: round(v, 2) for k, v in wl_summary(reqs).items()})

        names = [args.scheduler] if args.cmd == "simulate" else [
            "static", "dynamic", "continuous", "chunked", "adaptive", "harp"
        ]
        rows = []
        for name in names:
            kw = {}
            if args.cmd == "simulate" and args.token_budget and name in ("chunked",):
                kw["token_budget"] = args.token_budget
            if name in ("adaptive", "harp", "rl"):
                kw["cost_model"] = cost
                kw["ttft_slo"] = args.ttft_slo
                kw["tpot_slo"] = args.tpot_slo
            res = _sim(name, reqs, cost, args.block_size, **kw)
            rows.append(summarize(res, slo))
            if args.cmd == "simulate":
                print("per task:", by_task(res))
        print(format_table(rows))
        return

    dispatch = {
        "serve": _cmd_serve,
        "submit": _cmd_submit,
        "bench-concurrent": _cmd_bench_concurrent,
        "monitor": _cmd_monitor,
        "budgets": _cmd_budgets,
        "kv-view": _cmd_kv_view,
        "import-model": _cmd_import_model,
        "profile-hw": _cmd_profile_hw,
        "compare-live": _cmd_compare_live,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
