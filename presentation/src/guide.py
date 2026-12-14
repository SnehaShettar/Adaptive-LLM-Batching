from reportlab.lib.pagesizes import A4
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, Image, KeepTogether, CondPageBreak)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

F = "/usr/share/fonts/truetype/"
pdfmetrics.registerFont(TTFont("Body", F + "crosextra/Carlito-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Body-B", F + "crosextra/Carlito-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-I", F + "crosextra/Carlito-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Body-BI", F + "crosextra/Carlito-BoldItalic.ttf"))
addMapping("Body", 0, 0, "Body"); addMapping("Body", 1, 0, "Body-B")
addMapping("Body", 0, 1, "Body-I"); addMapping("Body", 1, 1, "Body-BI")
pdfmetrics.registerFont(TTFont("Head", F + "dejavu/DejaVuSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "dejavu/DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("Sym", F + "dejavu/DejaVuSans.ttf"))

TEAL = colors.HexColor("#008A7E"); DEEP = colors.HexColor("#1F4A47"); INK = colors.HexColor("#23302E")
MUTED = colors.HexColor("#66726F"); MIST = colors.HexColor("#E4EEEA"); GRID = colors.HexColor("#DDE3DE")
TERRA = colors.HexColor("#C96A45"); STONE = colors.HexColor("#F3F5F1")

ss = {
    "h1": ParagraphStyle("h1", fontName="Head", fontSize=17, leading=22, textColor=DEEP, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Head", fontSize=12.5, leading=16, textColor=DEEP, spaceBefore=10, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="Body", fontSize=11, leading=15, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("s", fontName="Body", fontSize=9.5, leading=12.5, textColor=MUTED),
    "li": ParagraphStyle("li", fontName="Body", fontSize=11, leading=14.5, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2.5),
    "q": ParagraphStyle("q", fontName="Body-B", fontSize=11, leading=14.5, textColor=DEEP, spaceBefore=7, spaceAfter=1.5),
    "a": ParagraphStyle("a", fontName="Body", fontSize=10.6, leading=14.2, textColor=INK, leftIndent=10, spaceAfter=2),
    "code": ParagraphStyle("c", fontName="Mono", fontSize=8.6, leading=11.5, textColor=colors.HexColor("#E8EFEC"),
                           backColor=colors.HexColor("#22302E"), borderPadding=(6, 7, 6, 7), spaceBefore=4, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.8, leading=12.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-B", fontSize=9.8, leading=12.5, textColor=DEEP),
}


def P(t, s="p"): return Paragraph(t, ss[s])
def bullets(items): return [Paragraph(i, ss["li"], bulletText="•") for i in items]
def code(lines): return Paragraph("<br/>".join(l.replace(" ", "&nbsp;") for l in lines), ss["code"])


def table(rows, widths, head=True):
    data = [[Paragraph(c, ss["cellb"] if (head and r == 0) or c_i == 0 else ss["cell"]) for c_i, c in enumerate(row)]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.5, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), MIST))
    for r in range(1 if head else 0, len(rows)):
        if (r % 2 == 0) == head:
            st.append(("BACKGROUND", (0, r), (-1, r), STONE))
    t.setStyle(TableStyle(st))
    return t


def box(flow, bg=MIST):
    t = Table([[flow]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def deco(c, d):
    c.saveState()
    c.setFont("Body", 8.5); c.setFillColor(MUTED)
    c.drawString(20 * mm, 12 * mm, "Team 1 · Project 14 · Adaptive Batching and Request Scheduling for LLM Inference")
    c.drawRightString(190 * mm, 12 * mm, str(d.page))
    c.restoreState()


def cover(c, d):
    c.saveState()
    c.setFillColor(DEEP); c.rect(0, 297 * mm - 98 * mm, 210 * mm, 98 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("Head", 23)
    c.drawString(20 * mm, 297 * mm - 40 * mm, "Adaptive Batching and Request")
    c.drawString(20 * mm, 297 * mm - 50 * mm, "Scheduling for LLM Inference")
    c.setFont("Body", 13); c.setFillColor(colors.HexColor("#B9D3CC"))
    c.drawString(20 * mm, 297 * mm - 62 * mm, "Project guide, study plan and viva preparation")
    c.drawString(20 * mm, 297 * mm - 82 * mm, "Team 1  ·  Project No. 14  ·  Bhoomi B, Sneha, Sanket Y U")
    c.restoreState()
    deco(c, d)


doc = BaseDocTemplate("Team1_Project14_Study_Guide.pdf", pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=18 * mm, bottomMargin=20 * mm, title="Project 14 Study Guide",
                      author="Team 1: Bhoomi B, Sneha, Sanket Y U")
fr = Frame(20 * mm, 20 * mm, 170 * mm, 259 * mm, id="f")
fr_cover = Frame(20 * mm, 20 * mm, 170 * mm, 172 * mm, id="fc")
doc.addPageTemplates([PageTemplate("cover", [fr_cover], onPage=cover), PageTemplate("body", [fr], onPage=deco)])
from reportlab.platypus import NextPageTemplate

S = []
# ---------------------------------------------------------------- cover page content
S += [NextPageTemplate("body"),
      P("How to use this guide", "h2"),
      P("This is your map of the project. Read <b>Section 1</b> to know what you are building, follow <b>Section 3</b> week by week, "
        "study the topics in <b>Section 5</b> in the order given, and rehearse the <b>viva questions in Section 6</b> out loud. "
        "Every number quoted here comes from the code in the repository (<font face='Mono' size='9'>results/*.csv</font>)."),
      Spacer(1, 4),
      P("The project in one paragraph", "h2"),
      P("When many people use a large language model at once, the GPU must decide every few milliseconds <i>which</i> requests to "
        "process together (batching) and <i>in what order</i> (scheduling). Prompts are processed fast and in parallel, but answers "
        "come one token at a time and each request keeps a growing KV cache in GPU memory. We built a serving engine with five "
        "schedulers and showed that an <b>adaptive</b> scheduler, which sizes every batch at the GPU's roofline knee and serves "
        "short jobs first without starving long ones, handles more traffic within latency targets than the methods used by "
        "today's systems."),
      Spacer(1, 4),
      box(Paragraph("<b>Headline results</b> (simulated A100-40GB, Llama-2-7B):<br/>"
                    "• Holds ≥ 99% SLO up to <b>4.5 req/s</b> vs 3.5 for vLLM-style continuous batching (<b>+29%</b>)<br/>"
                    "• At 4.5 req/s: goodput <b>4.12 vs 1.46</b> req/s, p99 TTFT <b>1.9 s vs 37 s</b>, p99 token gap <b>32 ms vs 256 ms</b><br/>"
                    "• Best fixed chunk size is 256 on A100 but 1024 on L4; adaptive matches the best in both with zero tuning<br/>"
                    "• Real GPU engine verified: batched output is token-for-token identical to one-by-one decoding", ss["p"])),
      PageBreak()]

# ---------------------------------------------------------------- 1. parts
S += [P("1. What you are building: every part", "h1"),
      P("The repository <font face='Mono' size='9'>adaptive-llm-batching/</font> has these parts. Each row says what the part does and "
        "which idea you must understand to explain it.")]
S.append(table([
    ["Part (file)", "What it does", "Concept to master"],
    ["request.py", "Tracks one request: prompt length, tokens generated, tokens whose K/V are cached, timestamps.",
     "pending = prompt + generated − computed. One rule covers prefill, chunked prefill, decode and recompute."],
    ["workload.py", "Generates arrivals (Poisson or bursty Gamma) and log-normal prompt/output lengths for chat, summarize, code.",
     "Poisson process, coefficient of variation, heavy-tailed lengths."],
    ["kv_cache.py", "Paged block manager: 16-token blocks, per-request block tables, allocate / grow / free.",
     "PagedAttention, internal vs external fragmentation, OS paging analogy."],
    ["cost_model.py", "Predicts one iteration's time as overhead + max(compute time, memory time).",
     "Roofline model, arithmetic intensity, why decode is memory-bound."],
    ["engine.py", "The iteration loop: deliver arrivals, schedule, execute, apply tokens, finish.",
     "Discrete-event simulation, virtual clock."],
    ["metrics.py", "TTFT, TPOT, inter-token latency, E2E percentiles, throughput, SLO attainment, goodput.",
     "Tail latency (p99), why goodput beats throughput."],
    ["schedulers/<br/>static.py", "Static and dynamic batching: padded, run to completion, reserve max length.",
     "Head-of-line blocking, padding waste."],
    ["schedulers/<br/>continuous.py", "Orca/vLLM style: join/leave every iteration, prefill-first, recompute preemption.",
     "Iteration-level scheduling, generation stalls."],
    ["schedulers/<br/>chunked.py", "Sarathi style: decode-first, prompts split into chunks under a fixed token budget.",
     "Chunked prefill, stall-free batching."],
    ["schedulers/<br/>adaptive.py", "Our scheduler: knee-sized budget, latency/catch-up modes, SJF + aging, memory-aware admission.",
     "Roofline knee, binary search, SJF, starvation and aging, admission control."],
    ["predictor.py", "Learns typical output length per task type online (moving average).",
     "Online learning, exponential moving average."],
    ["gpu/model.py", "From-scratch GPT-2 that runs ragged batches over a paged KV cache; loads real HF weights.",
     "Transformer decoder, attention masks, gather by block table."],
    ["gpu/executor.py", "Runs the scheduler's batch on the GPU and measures time with cuda synchronise.",
     "GPU timing, asynchronous kernels."],
    ["gpu/profile.py", "Measures prefill and decode on your GPU and fits FLOP/s, bandwidth and overhead.",
     "Micro-benchmarking, linear regression, calibration."],
    ["benchmarks/", "Experiments E1–E5 and the plotting script.", "Experimental design, ablation, fair baselines."],
    ["tests/", "24 pytest tests, including token-exact correctness of the GPU engine.", "Testing as proof of correctness."],
], [40 * mm, 66 * mm, 64 * mm]))
S += [Spacer(1, 6), Image("/home/claude/adaptive-llm-batching/results/figures/fig_roofline.png", width=125 * mm, height=73 * mm),
      P("The core idea in one picture: adding prompt tokens to a decode step costs nothing until compute time catches up with memory "
        "time (the knee), and the knee moves with the number of running requests.", "small"),
      PageBreak()]

# ---------------------------------------------------------------- 2. adaptive explained
S += [P("2. The adaptive scheduler, explained simply", "h1"),
      P("Every iteration the scheduler answers two questions: <b>how many tokens</b> go into this GPU step, and <b>whose</b>."),
      P("A. How many tokens: the roofline knee", "h2"),
      P("A decode step reads all model weights and every running request's KV cache from GPU memory, but does very little arithmetic; "
        "the tensor cores are mostly idle. If we add some prompt tokens to the same step, they use that idle compute for free. "
        "This stays true until compute time equals memory time: the <b>knee</b>. Past the knee every extra token slows down all "
        "running requests. With 16 requests decoding the knee is about 176 tokens; with 96 it is about 512. So the scheduler "
        "binary-searches, every step, the largest prompt chunk with predicted compute ≤ predicted memory time."),
      *bullets(["<b>Latency mode</b>: when the GPU is nearly idle (≤ 1 prompt waiting, ≤ 8 requests decoding) allow a step of up to "
                "60% of the TPOT target, so a single prompt finishes in one step and TTFT stays low.",
                "<b>Catch-up mode</b>: if the oldest waiting request has used more than 25% of its 2 s TTFT budget <i>and</i> the KV cache "
                "is less than half full, compute is the bottleneck, so spend the slack in TPOT (steps are ~30 ms against a 100 ms target) "
                "to admit prompts faster. If the KV cache is nearly full, memory is the bottleneck and admitting faster would only cause "
                "preemptions, so stay at the knee.",
                "<b>Self-correction</b>: the scheduler compares measured with predicted step time and keeps a correction factor. On a real "
                "GPU the latency model comes from <font face='Mono' size='9'>gpu/profile.py</font>."]),
      P("B. Whose tokens: shortest job first with aging", "h2"),
      P("Waiting requests are sorted by <b>score = predicted remaining work (seconds) − 2 × time already waited (seconds)</b>. "
        "Short jobs go first, which reduces average waiting (like SJF in operating systems). The aging term grows the longer a request "
        "waits, so a long request is eventually first in line: no starvation. The remaining work uses the output-length predictor, which "
        "learns the typical length of chat, summarize and code answers from requests that already finished."),
      P("C. Memory-aware admission and eviction", "h2"),
      P("Before admitting a request, the scheduler keeps free KV blocks for 10% of the predicted future growth of requests already running. "
        "This reduces preemptions (a preempted request loses its KV cache and must recompute it). When preemption is unavoidable, it evicts "
        "the request with the most predicted remaining work, because that one would hold memory the longest."),
      P("D. One iteration, step by step", "h2"),
      *bullets(["1. Give every generating request its next token (decode first). Preempt if a new block is needed and none is free.",
                "2. Choose the mode: throughput (knee), latency (idle) or catch-up (TTFT at risk, memory free).",
                "3. Binary-search the token budget using the latency model.",
                "4. Fill the remaining budget: continue partially processed prompts, then admit waiting requests by score.",
                "5. Run the step; update the length predictor and the latency correction."]),
      PageBreak()]

# ---------------------------------------------------------------- 3. plan
S += [P("3. What you have to do: a six-week plan", "h1"),
      P("The repository already contains a working version with history. To truly own it, rebuild it in this order on your own "
        "branches, one commit per row, and run <font face='Mono' size='9'>pytest -q</font> before every commit.")]
S.append(table([
    ["Week", "Tasks", "Commit(s)", "Owner"],
    ["1", "Study Sections 5.1–5.3. Set up repo, venv, README. Write Request and the workload generator with tests.",
     "chore: scaffold · feat: request + workload", "All · Bhoomi"],
    ["2", "Write the KV block manager and the roofline cost model. Check numbers by hand (15 ms decode, 86 ms 1024-token prefill).",
     "feat: KV manager + cost model", "Sneha"],
    ["3", "Engine loop, metrics, static/dynamic/continuous baselines. Reproduce: continuous far ahead of static.",
     "feat: engine, metrics, baselines", "Sneha + Bhoomi"],
    ["4", "Chunked prefill, then the adaptive scheduler step by step: knee → SJF/aging → predictor → memory reserve → modes.",
     "feat: chunked + adaptive · feat(adaptive): catch-up", "Sanket"],
    ["5", "Run E1–E5, make plots, write results. GPU engine: model, executor, correctness tests.",
     "feat: experiments · feat(gpu): engine", "Bhoomi · Sanket + Sneha"],
    ["6", "Run on a real GPU (Colab T4 is enough): profile, run_real for all schedulers. Finish report, slides, rehearse viva.",
     "feat(gpu): profiler · docs: results", "All"],
], [13 * mm, 85 * mm, 47 * mm, 25 * mm]))
S += [P("Git workflow", "h2"),
      code(["git checkout -b feat/kv-cache",
            "# write code + tests",
            "pytest -q",
            "git add -A",
            "git commit -m \"feat: paged KV-cache block manager\"",
            "git push -u origin feat/kv-cache        # open pull request, teammate reviews, merge",
            "git tag -a v1.0-final -m \"Final submission\"   # at the end"]),
      P("Commit messages follow <i>type: summary</i> (feat, fix, test, docs, perf, chore). The delivered repository has 12 commits in "
        "this order and a tag <font face='Mono' size='9'>v1.0-final</font>; see <font face='Mono' size='9'>docs/TEAM_WORKFLOW.md</font>."),
      P("How to run everything", "h2"),
      code(["python -m venv .venv && source .venv/bin/activate",
            "pip install -r requirements.txt",
            "pytest -q                                          # 24 tests",
            "python -m adaptbatch.cli compare --rate 4.5        # all 5 schedulers, one table",
            "python benchmarks/run_sweep.py                     # E1-E5  (~1-2 min)",
            "python benchmarks/plot_results.py                  # results/figures/*.png",
            "",
            "# real GPU (Google Colab: Runtime > Change runtime type > GPU)",
            "pip install torch transformers",
            "python -m adaptbatch.gpu.profile --model gpt2 --out results/calibration.json",
            "python -m adaptbatch.gpu.run_real --model gpt2 --scheduler all --rate 20 \\",
            "       --num-requests 300 --calibration results/calibration.json --num-blocks 1024"]),
      box(Paragraph("<b>Important for honesty:</b> the large experiments are simulated with a roofline model. The GPU engine was verified "
                    "for correctness on CPU; you must run it on a GPU yourselves and report those numbers as your real-hardware results. "
                    "Increase <font face='Mono' size='9'>--rate</font> until continuous batching starts missing the SLO.", ss["p"]),
          colors.HexColor("#F6E9E2")),
      PageBreak()]

# ---------------------------------------------------------------- 4. results to quote
S += [P("4. Results you should be able to quote", "h1")]
S.append(table([
    ["Experiment", "Finding"],
    ["E1 load sweep", "≥ 99% SLO up to 4.5 req/s (adaptive) vs 4.0 (chunked-512) vs 3.5 (continuous). Static/dynamic ~140 tok/s, 5–7× lower."],
    ["E1 at 4.5 req/s", "Goodput 4.12 vs 1.46 req/s; p99 TTFT 1.9 s vs 37.2 s; p99 inter-token gap 32 ms vs 256 ms; preemptions 11 vs 88."],
    ["E2 robustness", "Best fixed budget: 256 (A100 chat), 256 (A100 RAG), 1024 (L4). Adaptive: 84.5%, 35.5%, 99.7% vs best fixed 82.0%, 31.8%, 100%."],
    ["E3 burstiness", "At CV 2: adaptive 88.6%, chunked-256 83.9%, continuous 20.7%. At CV 4 everyone is overloaded (~14%)."],
    ["E4 ablation", "Full 90.7%. FCFS 87.3%. No memory reserve 93.0% but 3.6× preemptions. AIMD controller 21.4%. Fixed 512: 39.4%. Cost model 30% wrong: 86.2%."],
    ["Correctness", "GPU engine output identical to sequential greedy decoding for continuous, chunked and adaptive, including after preemption."],
], [32 * mm, 138 * mm]))
S += [Spacer(1, 8), Image("/home/claude/adaptive-llm-batching/results/figures/fig_slo_vs_rate.png", width=130 * mm, height=76 * mm),
      PageBreak()]

# ---------------------------------------------------------------- 5. study
S += [P("5. What you have to study", "h1"),
      P("Study in this order. For each topic, the <b>must know</b> column is what examiners usually probe.")]
S.append(table([
    ["Topic", "Must know", "Where to learn"],
    ["5.1 GPU architecture", "SMs, warps, tensor cores, HBM vs on-chip SRAM, peak FLOP/s vs bandwidth (A100: 312 TFLOP/s, 1.55 TB/s), kernel launch overhead, why cuda.synchronize() is needed for timing.",
     "NVIDIA CUDA C Programming Guide (ch. 1–5); NVIDIA A100 whitepaper"],
    ["5.2 Roofline model", "Arithmetic intensity = FLOPs / bytes. Ridge point = peak FLOP/s ÷ bandwidth (≈ 200 for A100). Decode has intensity ≈ batch size, so it is memory-bound.",
     "Williams, Waterman, Patterson, “Roofline”, CACM 2009"],
    ["5.3 Transformer inference", "Self-attention, causal mask, Q/K/V, KV cache and why it exists, prefill vs decode, KV size = 2 × layers × heads × head_dim × bytes per token.",
     "“Attention Is All You Need” (2017); Karpathy’s nanoGPT; our gpu/model.py"],
    ["5.4 Batching in serving", "Static vs dynamic vs continuous batching, padding, head-of-line blocking, iteration-level scheduling.",
     "Orca (Yu et al., OSDI 2022)"],
    ["5.5 Memory management", "Paging, block tables, fragmentation, preemption by recompute vs swap.",
     "vLLM / PagedAttention (Kwon et al., SOSP 2023)"],
    ["5.6 Chunked prefill", "Generation stalls, decode-first batching, token budget.",
     "Sarathi-Serve (Agrawal et al., OSDI 2024)"],
    ["5.7 Metrics and SLOs", "TTFT, TPOT, p99, goodput, why averages hide tails.",
     "DistServe (Zhong et al., OSDI 2024)"],
    ["5.8 Scheduling theory", "FCFS, SJF (optimal mean wait), starvation and aging, Little’s law L = λW, utilisation and why queues explode near 100%.",
     "Any OS textbook (Silberschatz ch. 5); queueing basics"],
    ["5.9 Control", "Feedback control, AIMD (TCP), model-based vs model-free control, why ours beat AIMD here.",
     "TCP congestion control notes"],
    ["5.10 Tools", "Python, numpy, PyTorch tensors and indexing, pytest, git branching, matplotlib.",
     "Official docs"],
], [33 * mm, 89 * mm, 48 * mm]))
S += [P("Quick formulas to remember", "h2"),
      *bullets(["Decode step time ≈ (weights bytes + KV bytes read) ÷ bandwidth = (13.4 GB + n·ctx·0.5 MB) ÷ 1.24 TB/s",
                "Prefill time ≈ 2 × parameters × tokens ÷ (peak FLOP/s × MFU) = 2 × 6.7e9 × tokens ÷ 1.7e14",
                "KV per token (Llama-2-7B) = 2 × 32 layers × 32 heads × 128 × 2 bytes = 0.5 MB",
                "KV capacity = (0.9 × 40 GB − 13.4 GB − 2 GB) ÷ 0.5 MB ≈ 39,000 tokens",
                "Little’s law: average requests in system = arrival rate × average time in system"]),
      PageBreak()]

# ---------------------------------------------------------------- 6/7 viva
QA = [
    ("Basics", [
        ("What problem does your project solve?", "Deciding, every GPU iteration, which LLM requests to batch together and how many tokens of each, so that the most requests meet latency targets (goodput) without starving long requests or running out of KV memory."),
        ("Why do LLM servers batch requests?", "Decoding one token reads all weights from GPU memory (13.4 GB for 7B) but does little math. Batching 32 requests reuses that read for 32 tokens, so throughput rises almost linearly while step time barely grows (15 ms to 26 ms)."),
        ("What is the difference between prefill and decode?", "Prefill processes all prompt tokens in parallel: large matrix multiplies, compute-bound, determines TTFT. Decode generates one token per request per step: memory-bound, determines TPOT."),
        ("What is the KV cache and why is it needed?", "Keys and values of every previous token at every layer. Without it, each new token would recompute attention inputs for the whole sequence (quadratic work). It costs memory: 0.5 MB per token for Llama-2-7B."),
        ("Define TTFT, TPOT and goodput.", "TTFT: arrival to first output token. TPOT: average time between output tokens after the first. Goodput: requests per second that meet both TTFT and TPOT targets."),
        ("Why goodput instead of throughput?", "A server can have high throughput while many users wait 30 s. Goodput only counts requests users are satisfied with, so it captures both efficiency and latency."),
    ]),
    ("Baselines", [
        ("What is wrong with static batching?", "It waits for a full batch, pads prompts, and runs until the longest request ends. Short requests sit idle (head-of-line blocking) and memory is reserved for the maximum length. We measured ~140 tok/s versus ~720 for continuous batching at 3 req/s."),
        ("How does dynamic batching differ?", "It dispatches on batch full or a timeout, which helps light traffic, but it is still run-to-completion, so it has the same blocking problem."),
        ("What is continuous (iteration-level) batching?", "Scheduling happens every iteration: finished requests leave immediately and new ones join as soon as memory allows. Introduced by Orca, used by vLLM."),
        ("What is a generation stall?", "In continuous batching a new long prompt is processed in a prefill-only step, freezing every running request for that step. We measured p99 token gaps of 256 ms."),
        ("What does chunked prefill fix and what remains?", "It splits prompts into chunks mixed with decodes so steps stay short. But the chunk size is fixed; the best value was 256 on A100 and 1024 on L4, and the wrong one lost up to 96 points of SLO."),
    ]),
    ("Our design", [
        ("What is the roofline knee in your scheduler?", "The prompt-chunk size at which the step's compute time equals its memory time. Below it, prompt tokens use idle compute for free; above it, every token slows all running requests."),
        ("Why does the knee change over time?", "Memory time grows with the number of running requests and their context lengths, so with more decoders there is more idle compute to fill: about 176 tokens with 16 requests, 512 with 96."),
        ("How do you find the budget each step?", "Binary search over chunk size using the latency model's compute and memory estimates; O(log 8192) ≈ 13 evaluations per step."),
        ("Explain latency mode and catch-up mode.", "Latency mode: when the GPU is nearly idle, allow a larger step so one prompt finishes quickly. Catch-up mode: when a waiting request has used over 25% of its TTFT budget and KV memory is less than half full, go past the knee up to 60% of the TPOT target to admit prompts faster."),
        ("Why is catch-up gated on KV usage?", "If memory is the bottleneck, admitting prompts faster only causes preemptions and recomputation. We saw catch-up hurt on the memory-bound A100 scenario and help on the compute-bound L4."),
        ("How do you avoid starvation with SJF?", "Aging: score = predicted remaining work − 2 × waiting time. Waiting reduces the score, so a long request eventually reaches the front. All requests completed in every experiment."),
        ("How do you predict output length?", "An online exponential moving average per task type, updated whenever a request finishes. It needs no training data. A learned predictor from the prompt text is future work."),
        ("What is preemption and how do you handle it?", "When KV memory runs out, a running request's cache is freed and it goes back to the queue; later its prompt plus generated tokens are recomputed. We evict the request with the most predicted remaining work and reserve memory for predicted growth to reduce preemptions (11 vs 88)."),
        ("What happens if the cost model is wrong?", "We tested a 30% error in compute speed: SLO attainment fell only from 90.7% to 86.2%. On real hardware the profiler fits the model, and a measured/predicted correction factor adapts at run time."),
        ("Why did AIMD perform so badly?", "AIMD only reacts to step time crossing a target. Steps stayed below 100 ms, so it kept growing the budget past the knee into the compute-bound region, wasting efficiency: 21.4% SLO versus 90.7%."),
    ]),
    ("Implementation and GPU", [
        ("How is your KV cache paged?", "Memory is split into 16-token blocks. Each request has a block table listing its blocks in order. In the GPU engine K/V tensors have shape [layer, block, slot, head, dim] and attention gathers each request's blocks through its table."),
        ("What is a ragged batch?", "A single forward pass over tokens from different requests with different lengths: linear layers run on all tokens at once; attention is computed per request with a causal mask offset by its cached context."),
        ("How did you verify correctness?", "Tests compare the engine's output with a plain dense forward pass, and the served tokens with one-by-one greedy decoding, for continuous, chunked and adaptive scheduling with preemption. They match exactly."),
        ("Why not just use HuggingFace generate?", "It pads a fixed batch and runs to completion, so it cannot add or remove requests between iterations. Continuous batching needs control over every step."),
        ("Why do you call torch.cuda.synchronize() when timing?", "CUDA kernels run asynchronously; without synchronising, the CPU timer would stop before the GPU has finished."),
        ("How does the profiler calibrate the model?", "It times prefill-only steps of different lengths (slope gives seconds per token, hence effective FLOP/s) and decode steps of different sizes (slope against bytes moved gives bandwidth). It writes them to a JSON file used by the scheduler and simulator."),
        ("Why is your attention slower than vLLM's?", "We gather K/V into a dense tensor every step and use PyTorch's attention. vLLM uses a fused CUDA PagedAttention kernel that reads blocks directly without copying."),
        ("Is this parallel computing? Where is the parallelism?", "Data parallelism across tokens and requests in every GEMM (thousands of CUDA threads on tensor cores), parallelism across attention heads, and request-level parallelism through batching. The scheduler's job is to keep that parallel hardware fully used."),
    ]),
    ("Evaluation and limitations", [
        ("Why simulate instead of only using a GPU?", "Large sweeps (5 schedulers × 8 rates × 300 s, several seeds and scenarios) would take many GPU hours. The simulator follows the same scheduler code and is calibrated from the real GPU."),
        ("How did you make the comparison fair?", "Same engine, same KV capacity, same random trace and seed for every scheduler; baselines follow the published designs; results averaged over 3 seeds for the ablation."),
        ("What are the limitations?", "Main results are simulated; attention is not a fused kernel; single GPU; recompute-only preemption; synthetic lengths; the scheduler's latency model equals the simulator's (we tested sensitivity with a 30% error)."),
        ("What happens under very bursty load?", "At CV 2 adaptive kept 88.6% versus 20.7% for continuous; at CV 4 every scheduler is overloaded (~14%) because no scheduler can create capacity."),
        ("What would you do next?", "Run on A100/T4 and compare with vLLM, train a prompt-based length predictor, add prefix caching, CPU swapping and multi-GPU, and replay real traces (ShareGPT, Azure)."),
        ("What is Little’s law and how does it apply?", "L = λW: average number in system equals arrival rate times time in system. Near capacity W grows sharply, so queue length explodes, which is why TTFT p99 jumps when the rate passes capacity."),
    ]),
]
S += [P("6. Viva questions and answers", "h1"),
      P("Practise answering in your own words in under a minute each. Each member should be able to answer all of them.")]
n = 1
for sec, qs in QA:
    S.append(CondPageBreak(30 * mm))
    S.append(P(sec, "h2"))
    for q, a in qs:
        S.append(KeepTogether([P(f"Q{n}. {q}", "q"), P(a, "a")]))
        n += 1
S.append(CondPageBreak(120 * mm))

# ---------------------------------------------------------------- 8 outcomes
S += [P("7. Learning outcomes", "h1"),
      P("After this project you should be able to:"),
      *bullets(["<b>Explain</b> how transformer inference runs on a GPU and why decode is memory-bound while prefill is compute-bound.",
                "<b>Apply</b> the roofline model to predict the time of a GPU workload from FLOPs and bytes moved.",
                "<b>Design</b> a memory manager (paged KV cache) and reason about fragmentation and preemption.",
                "<b>Implement</b> continuous batching and a paged-attention transformer in PyTorch and prove it correct with tests.",
                "<b>Design and analyse</b> scheduling policies (FCFS, SJF, aging) and feedback control for a real system.",
                "<b>Evaluate</b> systems with tail latency, SLO attainment and goodput, using fair baselines, sweeps and ablations.",
                "<b>Work</b> as a team with Git branches, reviews, tests and reproducible experiments."]),
      P("Project outcomes (deliverables)", "h2"),
      *bullets(["Working, tested Python package with five schedulers and two execution back-ends.",
                "Experiment suite reproducing every chart; results tables in docs/EXPERIMENTS.md.",
                "21-slide presentation with speaker notes; this study guide; Git history with 12 commits and a release tag."]),
      P("Checklist before the viva", "h2"),
      *(P(x, "li") for x in ["<font face='Sym'>☐</font>  Each member can run the tests and one simulation live.",
                "<font face='Sym'>☐</font>  Each member can draw the architecture and the roofline knee on a whiteboard.",
                "<font face='Sym'>☐</font>  You ran the GPU engine on a real GPU and have its table ready.",
                "<font face='Sym'>☐</font>  You can quote the five headline numbers without notes.",
                "<font face='Sym'>☐</font>  You can state two limitations honestly and what you would do next.",
                "<font face='Sym'>☐</font>  git log shows commits from each member on their own branches."]),
      ]

doc.build(S)
print("ok")
