const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const L = require("react-icons/lu");
const D = require("./data.json");
const { applyTheme } = require("/root/.claude/skills/synced/0da09ed9-2ed6-4acf-be4a-c00a37d5ecd6_39b018f6-a752-40a7-ab38-5f95170ee11a/pptx/scripts/apply_theme.js");

// ---------- theme: calm teal / sage / stone ----------
const HEX = {
  ink: "23302E", deep: "1F4A47", white: "FFFFFF", stone: "F3F5F1",
  teal: "008A7E", terracotta: "C96A45", slate: "3F78B5", ochre: "B8862B",
  plum: "9A5F9E", sage: "8FB3A8", muted: "66726F", grid: "DDE3DE", mist: "E4EEEA",
};
const THEME = {
  name: "Calm Teal", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.deep, lt2: HEX.stone,
    accent1: HEX.teal, accent2: HEX.terracotta, accent3: HEX.slate,
    accent4: HEX.ochre, accent5: HEX.plum, accent6: HEX.sage,
    hlink: HEX.slate, folHlink: HEX.plum,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Adaptive Batching and Request Scheduling for LLM Inference";
pres.author = "Team 1 - Bhoomi B, Sneha, Sanket Y U";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9,
        fontFace: "+mj-lt", fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.05, w: 11.7, h: 0.6,
        fontSize: 20, color: "B9D3CC", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.9, w: 11.5, h: 1.1,
        fontFace: "+mj-lt", fontSize: 40, bold: true, color: C.background1, align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.05, w: 11.5, h: 0.6,
        fontSize: 18, color: "B9D3CC", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: "B9D3CC", align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
        fontFace: "+mj-lt", fontSize: 36, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Team 1  ·  Project 14  ·  Adaptive Batching for LLM Inference",
        options: { x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 10, color: HEX.muted, margin: 0 } } },
  ],
  slideNumber: { x: 12.1, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: HEX.muted, align: "right" },
});

// ---------- helpers ----------
async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const png = await sharp(Buffer.from(svg)).resize(size, size).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}
async function iconCircle(slide, Comp, x, y, d, bg, fg, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: name + " circle" });
  const pad = d * 0.24;
  slide.addImage({ data: await icon(Comp, fg), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: name + " icon", altText: name });
}
function card(slide, x, y, w, h, name, fill = HEX.white) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: HEX.grid, width: 0.75 },
    shadow: { type: "outer", color: "9FB1AA", opacity: 0.18, blur: 8, offset: 2, angle: 90 }, objectName: name,
  });
}
function txt(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top" }, o));
}
const chartBase = () => ({
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
  valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineColor: HEX.grid, valAxisLineShow: false, legendFontSize: 12, legendColor: HEX.ink,
  dataLabelColor: HEX.ink, dataLabelFontSize: 11, catAxisTitleColor: HEX.muted, valAxisTitleColor: HEX.muted,
  catAxisTitleFontSize: 12, valAxisTitleFontSize: 12, plotArea: { fill: { color: HEX.white } },
});
function add(master, section) { return pres.addSlide({ masterName: master, sectionTitle: section }); }

(async () => {
  // =====================================================================
  pres.addSection({ title: "Introduction" });
  // 1 — Title
  let s = add("TITLE_DARK", "Introduction");
  s.addText("Adaptive Batching and Request Scheduling for LLM Inference", { placeholder: "title" });
  s.addText("Parallel GPU computing  ·  Project No. 14  ·  Team 1", { placeholder: "body" });
  const names = ["Bhoomi B", "Sneha", "Sanket Y U"];
  for (let i = 0; i < 3; i++) {
    const x = 0.8 + i * 2.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.3, w: 2.35, h: 0.62, rectRadius: 0.31,
      fill: { color: "2C5D59" }, line: { color: "3F726D", width: 0.75 }, objectName: "member pill " + (i + 1) });
    txt(s, names[i], { x, y: 5.3, w: 2.35, h: 0.62, align: "center", valign: "middle", fontSize: 16, color: C.background1, bold: true });
  }
  s.addImage({ data: await icon(L.LuLayers, "2F6863", 512), x: 10.2, y: 4.3, w: 2.4, h: 2.4, objectName: "decor layers", altText: "layers" });
  s.addNotes("Introduce the team and the topic. One line: when many people use an LLM at once, the GPU has to decide which requests to process together and in what order. That decision is our project.");

  // 2 — Problem in numbers
  s = add("CONTENT", "Introduction");
  s.addText("Serving an LLM is a scheduling problem", { placeholder: "title" });
  txt(s, "Every model step can process many requests in parallel. Which ones, how many tokens of each, and in what order decides speed, cost and fairness.",
    { x: 0.6, y: 1.35, w: 12.1, h: 0.7, fontSize: 17, color: HEX.muted });
  const stats = [
    [L.LuMemoryStick, "13.4 GB", "of weights read from GPU memory to make ONE token for a 7B model"],
    [L.LuDatabase, "0.5 MB", "KV-cache memory held per token, per request (Llama-2-7B)"],
    [L.LuHourglass, "4 – 1500", "output tokens a request may need; the server cannot know in advance"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 2.4, 3.8, 3.5, "stat card " + (i + 1));
    await iconCircle(s, stats[i][0], x + 0.35, 2.75, 0.75, HEX.mist, HEX.teal, "stat " + (i + 1));
    txt(s, stats[i][1], { x: x + 0.35, y: 3.7, w: 3.2, h: 0.95, fontSize: 44, bold: true, color: C.text2, fontFace: "+mj-lt" });
    txt(s, stats[i][2], { x: x + 0.35, y: 4.75, w: 3.2, h: 1.3, fontSize: 15, color: HEX.ink });
  }
  s.addNotes("Three facts drive the whole project. 1) Generating each token reads all the weights: memory-bound, so batching many requests together is almost free. 2) Each request's KV cache takes half a megabyte per token, so a 40 GB GPU fits only about 39 thousand tokens in total. 3) Output length is unknown until the model stops.");

  // 3 — Prefill vs decode
  s = add("CONTENT", "Introduction");
  s.addText("Two phases with opposite bottlenecks", { placeholder: "title" });
  const ph = [
    [L.LuCpu, "Prefill  (reading the prompt)", HEX.slate,
      ["All prompt tokens processed in parallel", "Big matrix multiplies: compute-bound", "Decides time to first token (TTFT)", "1024-token prompt ≈ 86 ms on A100"]],
    [L.LuMemoryStick, "Decode  (writing the answer)", HEX.teal,
      ["One new token per request per step", "Streams weights + KV cache: memory-bound", "Decides time per output token (TPOT)", "1 request 15 ms, 32 requests 26 ms"]],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 6.2;
    card(s, x, 1.5, 5.9, 4.0, "phase card " + (i + 1));
    await iconCircle(s, ph[i][0], x + 0.4, 1.85, 0.8, HEX.mist, ph[i][2], "phase " + (i + 1));
    txt(s, ph[i][1], { x: x + 1.4, y: 1.95, w: 4.2, h: 0.6, fontSize: 21, bold: true, color: C.text2, valign: "middle" });
    txt(s, ph[i][3].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < 3 } })),
      { x: x + 0.45, y: 2.95, w: 5.1, h: 2.6, fontSize: 16, paraSpaceAfter: 10, color: HEX.ink });
  }
  txt(s, [{ text: "The opportunity:  ", options: { bold: true, color: HEX.teal } },
    { text: "decode leaves tensor cores idle, so prompt tokens can share the same step almost for free." }],
    { x: 0.6, y: 5.85, w: 12.1, h: 0.5, fontSize: 17 });
  s.addNotes("Prefill is compute-bound, decode is memory-bound. A decode step uses only a small part of the GPU's arithmetic power. This mismatch is the key idea our adaptive scheduler exploits later.");

  // 4 — Why batching works (native chart)
  s = add("CONTENT", "Introduction");
  s.addText("Batching makes decoding nearly free", { placeholder: "title" });
  const bl = D.batch.map(b => String(b[0]));
  s.addChart(pres.charts.BAR, [{ name: "Tokens per second", labels: bl, values: D.batch.map(b => Math.round(b[0] / b[1] * 1000)) }],
    Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 7.6, h: 5.2, barDir: "col", chartColors: [HEX.teal], showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", showLegend: false, barGapWidthPct: 60,
      showTitle: true, title: "Decode throughput vs batch size (A100, Llama-2-7B, model)", titleFontSize: 13, titleColor: HEX.ink,
      showCatAxisTitle: true, catAxisTitle: "requests decoded together", showValAxisTitle: true, valAxisTitle: "tokens / second", valAxisLabelFormatCode: "#,##0" }));
  card(s, 8.6, 1.6, 4.1, 4.9, "insight card");
  txt(s, "64×", { x: 8.95, y: 1.9, w: 3.5, h: 1.0, fontSize: 54, bold: true, color: HEX.teal, fontFace: "+mj-lt" });
  txt(s, "more tokens per step for only 2.5× the step time (15 ms → 38 ms).", { x: 8.95, y: 2.95, w: 3.5, h: 0.9, fontSize: 16 });
  txt(s, "But a bigger batch needs more KV memory, and a long request can hold everyone else back. Batching is the easy part; scheduling is the hard part.",
    { x: 8.95, y: 4.0, w: 3.5, h: 2.2, fontSize: 15, color: HEX.muted });
  s.addNotes("Numbers from our roofline cost model. 1 request: about 66 tokens per second. 64 requests: about 1700 tokens per second. That's why every serving system batches. The catch is memory and head-of-line blocking.");

  // 5 — Problem statement & objectives
  s = add("CONTENT", "Introduction");
  s.addText("Problem statement and objectives", { placeholder: "title" });
  card(s, 0.6, 1.5, 12.1, 1.45, "statement card", HEX.mist);
  txt(s, "Design a scheduler that decides, at every GPU iteration, which requests to run and how many tokens of each, so that the largest number of requests meet their latency targets, without starving long requests or running out of KV memory.",
    { x: 0.95, y: 1.68, w: 11.4, h: 1.1, fontSize: 17, color: HEX.ink, valign: "middle" });
  const objs = [
    [L.LuTimer, "TTFT ≤ 2 s", "time to first token"],
    [L.LuActivity, "TPOT ≤ 100 ms", "time per output token"],
    [L.LuTarget, "Goodput", "requests / s meeting both"],
    [L.LuShieldCheck, "No starvation", "every request finishes"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 3.35, 2.85, 2.9, "objective " + (i + 1));
    await iconCircle(s, objs[i][0], x + 0.3, 3.65, 0.7, HEX.mist, HEX.teal, "objective " + (i + 1));
    txt(s, objs[i][1], { x: x + 0.3, y: 4.55, w: 2.4, h: 0.6, fontSize: 20, bold: true, color: C.text2 });
    txt(s, objs[i][2], { x: x + 0.3, y: 5.15, w: 2.4, h: 0.8, fontSize: 15, color: HEX.muted });
  }
  s.addNotes("We measure success with goodput, as in the DistServe paper: the number of requests per second that meet BOTH latency targets. Raw throughput can look good while users wait 30 seconds.");

  // 6 — Existing approaches
  s = add("CONTENT", "Introduction");
  s.addText("How existing systems batch", { placeholder: "title" });
  const ap = [
    ["Static", "Wait for B requests, run them to completion", "Fast request waits for the slowest one", HEX.ochre],
    ["Dynamic", "Dispatch when full or after a timeout", "Still run-to-completion and padded", HEX.plum],
    ["Continuous", "Requests join and leave every step (Orca, vLLM)", "Long prompts stall all running decodes", HEX.terracotta],
    ["Chunked", "Split prompts into fixed-size chunks (Sarathi)", "One fixed chunk size is wrong somewhere", HEX.slate],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.55, 2.85, 4.6, "approach " + (i + 1));
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.85, w: 0.55, h: 0.55, fill: { color: ap[i][3] }, line: { color: ap[i][3] }, objectName: "approach dot " + (i + 1) });
    txt(s, String(i + 1), { x: x + 0.3, y: 1.85, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1 });
    txt(s, ap[i][0], { x: x + 1.0, y: 1.85, w: 1.7, h: 0.55, fontSize: 21, bold: true, color: C.text2, valign: "middle" });
    txt(s, ap[i][1], { x: x + 0.3, y: 2.7, w: 2.3, h: 1.4, fontSize: 15 });
    txt(s, "Weakness", { x: x + 0.3, y: 4.25, w: 2.3, h: 0.35, fontSize: 12, bold: true, color: HEX.terracotta });
    txt(s, ap[i][2], { x: x + 0.3, y: 4.6, w: 2.3, h: 1.3, fontSize: 15, color: HEX.muted });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: x + 2.88, y: 3.85, w: 0.17, h: 0, line: { color: HEX.sage, width: 2, endArrowType: "triangle" }, objectName: "arrow " + (i + 1) });
  }
  txt(s, "We implemented all four as baselines on the same engine, so the comparison is fair.", { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 15, color: HEX.muted, italic: true });
  s.addNotes("Static and dynamic batching: what you get with HuggingFace generate. Continuous batching: Orca at OSDI 2022, used by vLLM. Chunked prefill: Sarathi-Serve at OSDI 2024. Each fixes the previous one's weakness; our work fixes the fixed-chunk-size problem.");

  // =====================================================================
  pres.addSection({ title: "Design" });
  s = add("SECTION", "Design");
  s.addText("Our design", { placeholder: "title" });
  s.addText("One engine, five schedulers, two back-ends", { placeholder: "body" });

  // 8 — Architecture
  s = add("CONTENT", "Design");
  s.addText("System architecture", { placeholder: "title" });
  const box = (x, y, w, h, title, sub, fill, name) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: HEX.grid, width: 0.75 }, objectName: name });
    txt(s, [{ text: title, options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } }, { text: sub, options: { fontSize: 13, color: HEX.muted } }],
      { x: x + 0.15, y, w: w - 0.3, h, align: "center", valign: "middle" });
  };
  const arrow = (x, y, w, h, name) => s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: HEX.sage, width: 2, endArrowType: "triangle" }, objectName: name });
  box(0.6, 3.0, 2.2, 1.3, "Workload", "Poisson / bursty, 3 task types", HEX.white, "box workload");
  arrow(2.85, 3.65, 0.5, 0, "a1");
  box(3.4, 1.6, 6.2, 4.15, "", "", HEX.mist, "box engine");
  txt(s, "Engine loop  (every iteration)", { x: 3.6, y: 1.7, w: 5.8, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  box(3.7, 2.25, 2.7, 1.45, "Scheduler", "static · dynamic · continuous · chunked · adaptive", HEX.white, "box scheduler");
  box(6.65, 2.25, 2.7, 1.45, "KV block manager", "16-token pages, block tables", HEX.white, "box kv");
  box(3.7, 4.0, 2.7, 1.45, "Length predictor", "online, per task type", HEX.white, "box predictor");
  box(6.65, 4.0, 2.7, 1.45, "Latency model", "roofline + online correction", HEX.white, "box latency");
  arrow(9.65, 3.65, 0.5, 0, "a2");
  box(10.2, 1.6, 2.5, 1.9, "Simulator", "roofline cost model, any laptop", HEX.white, "box sim");
  box(10.2, 3.85, 2.5, 1.9, "Real GPU", "own GPT-2, paged attention, PyTorch", HEX.white, "box gpu");
  txt(s, "Same scheduler code runs in both back-ends; the GPU profiler calibrates the simulator.", { x: 0.6, y: 6.1, w: 12.1, h: 0.45, fontSize: 15, color: HEX.muted, italic: true });
  s.addNotes("Workload generator feeds the engine. Each iteration the scheduler picks a batch using the KV block manager, the length predictor and the latency model. The executor runs it: either the simulator, which asks the cost model how long the step takes, or the real GPU engine which actually runs GPT-2.");

  // 9 — Paged KV cache
  s = add("CONTENT", "Design");
  s.addText("Paged KV cache: memory without waste", { placeholder: "title" });
  card(s, 0.6, 1.5, 6.6, 4.9, "kv diagram card");
  txt(s, "Physical GPU memory, 16-token blocks", { x: 0.95, y: 1.75, w: 6, h: 0.4, fontSize: 14, bold: true, color: HEX.muted });
  const owner = [0, 1, 0, 2, 2, 1, null, 0, 2, null, 1, 0, null, 2, null, null, 1, null, 0, null, null, 2, null, null];
  const rc = [HEX.teal, HEX.slate, HEX.terracotta];
  for (let k = 0; k < 24; k++) {
    const cx = 0.95 + (k % 8) * 0.75, cy = 2.3 + Math.floor(k / 8) * 0.75;
    const o = owner[k];
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y: cy, w: 0.62, h: 0.62, rectRadius: 0.06,
      fill: { color: o === null ? HEX.stone : rc[o] }, line: { color: o === null ? HEX.grid : rc[o], width: 0.75 }, objectName: "block " + k });
    txt(s, String(k), { x: cx, y: cy, w: 0.62, h: 0.62, align: "center", valign: "middle", fontSize: 11, color: o === null ? HEX.muted : HEX.white });
  }
  const tables = [["Request A", "0 → 2 → 7 → 11 → 18", HEX.teal], ["Request B", "1 → 5 → 10 → 16", HEX.slate], ["Request C", "3 → 4 → 8 → 13 → 21", HEX.terracotta]];
  for (let i = 0; i < 3; i++) {
    s.addShape(pres.shapes.OVAL, { x: 0.95, y: 4.75 + i * 0.5, w: 0.25, h: 0.25, fill: { color: tables[i][2] }, line: { color: tables[i][2] }, objectName: "legend dot " + i });
    txt(s, [{ text: tables[i][0] + "   ", options: { bold: true } }, { text: "block table: " + tables[i][1], options: { color: HEX.muted } }],
      { x: 1.35, y: 4.7 + i * 0.5, w: 5.6, h: 0.35, fontSize: 14 });
  }
  const kvp = [
    ["No external fragmentation", "blocks need not be contiguous, any free block fits"],
    ["≤ 15 wasted slots per request", "only the last block is partly empty"],
    ["Grow one block at a time", "no need to reserve max length up front (static batching reserves 1500 tokens)"],
    ["Same tables drive real attention", "GPU engine gathers K/V through each block table"],
  ];
  txt(s, kvp.flatMap((p, k) => [{ text: p[0], options: { bold: true, color: C.text2, breakLine: true } },
    { text: p[1], options: { color: HEX.muted, breakLine: k < 3, fontSize: 14 } }]),
    { x: 7.6, y: 1.6, w: 5.1, h: 4.8, fontSize: 17, paraSpaceAfter: 8 });
  s.addNotes("This is the vLLM PagedAttention idea. GPU memory is cut into blocks of 16 tokens. Each request has a block table, like a page table in an operating system. In our real GPU engine, attention reads keys and values through these tables.");

  // 10 — Roofline knee (native chart)
  s = add("CONTENT", "Design");
  s.addText("Key insight: prompt tokens ride free until the knee", { placeholder: "title" });
  const roofSeries = Object.entries(D.roof).map(([k, v]) => ({ name: k + " requests", labels: D.roof_x.map(String), values: v }));
  s.addChart(pres.charts.LINE, roofSeries, Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 7.7, h: 5.2,
    chartColors: ["9FCFC9", "4FA89F", HEX.teal], lineSize: 2.5, lineDataSymbol: "none", showLegend: true, legendPos: "t",
    showCatAxisTitle: true, catAxisTitle: "prompt (prefill) tokens added to the step", showValAxisTitle: true, valAxisTitle: "step time (ms)",
    catAxisLabelFrequency: 2 }));
  card(s, 8.7, 1.6, 4.0, 4.9, "knee card");
  txt(s, [
    { text: "Flat part: ", options: { bold: true, color: HEX.teal } }, { text: "step is memory-bound; extra prompt tokens cost nothing.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Knee: ", options: { bold: true, color: HEX.teal } }, { text: "compute time = memory time.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "The knee moves: ", options: { bold: true, color: HEX.terracotta } }, { text: "≈176 tokens with 16 requests, ≈512 with 96. A fixed chunk size cannot follow it." },
  ], { x: 9.0, y: 1.9, w: 3.45, h: 4.4, fontSize: 16 });
  s.addNotes("This chart is the heart of the project. Each line is a decode batch of a different size. Adding prompt tokens to the step costs nothing until compute catches up with memory: the knee. Past it, every extra token slows all running requests. The knee position depends on how many requests are running, so it changes every iteration.");

  // 11 — Adaptive scheduler mechanisms
  s = add("CONTENT", "Design");
  s.addText("The adaptive scheduler: four mechanisms", { placeholder: "title" });
  const mech = [
    [L.LuGauge, "A. Knee-based batch size", "Each step, binary-search the largest prompt chunk whose compute time stays under the decode batch's memory time."],
    [L.LuZap, "Latency and catch-up modes", "Idle GPU: allow big steps for fast TTFT. Queue at risk and KV not full: spend TPOT slack to admit prompts faster."],
    [L.LuListOrdered, "B + C. Shortest job first, with aging", "Score = predicted remaining work − 2 × waiting time. Output length predicted online per task type."],
    [L.LuMemoryStick, "D. Memory-aware admission", "Keep KV blocks free for running requests' predicted growth; evict the longest-remaining request if forced."],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + (i % 2) * 6.2, y = 1.5 + Math.floor(i / 2) * 2.55;
    card(s, x, y, 5.9, 2.3, "mechanism " + (i + 1));
    await iconCircle(s, mech[i][0], x + 0.35, y + 0.35, 0.8, HEX.mist, HEX.teal, "mechanism " + (i + 1));
    txt(s, mech[i][1], { x: x + 1.4, y: y + 0.35, w: 4.3, h: 0.5, fontSize: 19, bold: true, color: C.text2 });
    txt(s, mech[i][2], { x: x + 1.4, y: y + 0.9, w: 4.3, h: 1.25, fontSize: 15, color: HEX.ink });
  }
  txt(s, "No per-GPU tuning: the latency model comes from profiling and corrects itself from measured step times.", { x: 0.6, y: 6.6, w: 12.1, h: 0.3, fontSize: 14, color: HEX.muted, italic: true });
  s.addNotes("A: the batch size is chosen at the knee, every step. Two modes stretch it when useful. B: among waiting requests, short predicted jobs go first, but waiting time earns credit so long jobs can't starve. C: the predictor learns typical output lengths per request type. D: admission leaves memory for running requests to grow, so fewer preemptions.");

  // 12 — Per-iteration decision flow
  s = add("CONTENT", "Design");
  s.addText("What happens in one iteration", { placeholder: "title" });
  const steps = [
    ["Decodes first", "every generating request gets its next token; preempt if KV is full"],
    ["Pick the mode", "throughput (knee) · latency (idle) · catch-up (TTFT at risk)"],
    ["Size the budget", "binary search on the latency model for the largest chunk that fits"],
    ["Fill with prompts", "continue partial prompts, then admit waiting requests by SJF + aging score"],
    ["Run and learn", "execute on GPU, update length predictor and latency correction"],
  ];
  for (let i = 0; i < 5; i++) {
    const y = 1.5 + i * 1.02;
    s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.12, w: 0.62, h: 0.62, fill: { color: i === 2 ? HEX.teal : HEX.white }, line: { color: HEX.teal, width: 1.5 }, objectName: "step dot " + (i + 1) });
    txt(s, String(i + 1), { x: 0.8, y: y + 0.12, w: 0.62, h: 0.62, align: "center", valign: "middle", fontSize: 16, bold: true, color: i === 2 ? HEX.white : HEX.teal });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: 1.11, y: y + 0.76, w: 0, h: 0.38, line: { color: HEX.sage, width: 1.5 }, objectName: "step link " + (i + 1) });
    txt(s, steps[i][0], { x: 1.7, y: y + 0.1, w: 3.2, h: 0.66, fontSize: 19, bold: true, color: C.text2, valign: "middle" });
    txt(s, steps[i][1], { x: 4.9, y: y + 0.1, w: 7.8, h: 0.66, fontSize: 16, color: HEX.ink, valign: "middle" });
  }
  s.addNotes("Walk through the loop. Decodes go first so running requests never stall. Then the mode, then the budget via binary search, then fill the remaining budget with prompt chunks in priority order. After the step, learn from what happened.");

  // =====================================================================
  pres.addSection({ title: "Results" });
  s = add("SECTION", "Results");
  s.addText("Results", { placeholder: "title" });
  s.addText("Simulated A100-40GB · Llama-2-7B · 300 s traces", { placeholder: "body" });

  // 14 — Setup
  s = add("CONTENT", "Results");
  s.addText("Experimental setup", { placeholder: "title" });
  const rows = [
    ["Hardware model", "A100-40GB: 312 TFLOP/s, 1.55 TB/s; also L4-24GB"],
    ["LLM", "Llama-2-7B fp16 (13.4 GB); also TinyLlama-1.1B; GPT-2 on real GPU"],
    ["KV capacity", "39,291 tokens = 2,455 blocks of 16"],
    ["Workload", "55% chat · 25% summarize · 20% code; prompt ≈ 700, output ≈ 270 tokens"],
    ["Arrivals", "Poisson 1 – 5.5 req/s; bursty with CV up to 4"],
    ["SLO", "TTFT ≤ 2 s and TPOT ≤ 100 ms"],
    ["Baselines", "static, dynamic, continuous (vLLM-style), chunked (Sarathi-style)"],
  ];
  s.addTable(rows.map((r, i) => [
    { text: r[0], options: { bold: true, color: C.text2, fill: { color: i % 2 ? HEX.white : HEX.mist } } },
    { text: r[1], options: { color: HEX.ink, fill: { color: i % 2 ? HEX.white : HEX.mist } } }]),
    { x: 0.6, y: 1.5, w: 12.1, colW: [3.0, 9.1], fontSize: 16, rowH: 0.62, border: { type: "solid", pt: 0.75, color: HEX.grid }, valign: "middle", margin: [0, 0.15, 0, 0.15] });
  s.addNotes("All numbers in the following slides come from running benchmarks/run_sweep.py. Same random seed and same trace for every scheduler.");

  // 15 — SLO vs rate
  s = add("CONTENT", "Results");
  s.addText("Adaptive holds the SLO at 29% more load", { placeholder: "title" });
  const rl = D.rates.map(r => String(r));
  s.addChart(pres.charts.LINE, [
    { name: "Continuous (vLLM-style)", labels: rl, values: D.slo_continuous },
    { name: "Chunked, fixed 512", labels: rl, values: D.slo_chunked },
    { name: "Adaptive (ours)", labels: rl, values: D.slo_adaptive },
  ], Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 8.0, h: 5.2, chartColors: [HEX.terracotta, HEX.slate, HEX.teal],
    lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 8, showLegend: true, legendPos: "b",
    valAxisMinVal: 0, valAxisMaxVal: 100, showCatAxisTitle: true, catAxisTitle: "request rate (req/s)", showValAxisTitle: true, valAxisTitle: "requests meeting SLO (%)" }));
  card(s, 9.0, 1.6, 3.7, 2.3, "stat capacity");
  txt(s, "4.5 req/s", { x: 9.3, y: 1.8, w: 3.2, h: 0.85, fontSize: 38, bold: true, color: HEX.teal, fontFace: "+mj-lt" });
  txt(s, "at ≥ 99% SLO, vs 3.5 for continuous and 4.0 for chunked", { x: 9.3, y: 2.7, w: 3.2, h: 1.0, fontSize: 15 });
  card(s, 9.0, 4.2, 3.7, 2.3, "stat static");
  txt(s, "5–7×", { x: 9.3, y: 4.4, w: 3.2, h: 0.85, fontSize: 38, bold: true, color: HEX.ochre, fontFace: "+mj-lt" });
  txt(s, "lower throughput for static / dynamic batching (~140 tok/s); they miss the SLO at every rate", { x: 9.3, y: 5.3, w: 3.2, h: 1.1, fontSize: 15 });
  s.addNotes("All three iteration-level schedulers are fine at low load. Continuous batching collapses after 3.5 requests per second, fixed-chunk after 4. Adaptive keeps 99 percent of requests within SLO up to 4.5. Static and dynamic are off the chart at the bottom.");

  // 16 — Tail latency stat callouts
  s = add("CONTENT", "Results");
  s.addText("At 4.5 req/s, users feel the difference", { placeholder: "title" });
  const cmp = [
    ["p99 time to first token", "37.2 s", "1.9 s", L.LuTimer],
    ["p99 gap between tokens", "256 ms", "32 ms", L.LuActivity],
    ["Goodput (req/s within SLO)", "1.46", "4.12", L.LuTarget],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.8, 4.0, "compare " + (i + 1));
    await iconCircle(s, cmp[i][3], x + 0.35, 1.8, 0.7, HEX.mist, HEX.teal, "compare " + (i + 1));
    txt(s, cmp[i][0], { x: x + 1.2, y: 1.8, w: 2.4, h: 0.7, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    txt(s, "Continuous", { x: x + 0.35, y: 2.85, w: 3.1, h: 0.35, fontSize: 13, color: HEX.muted });
    txt(s, cmp[i][1], { x: x + 0.35, y: 3.2, w: 3.1, h: 0.75, fontSize: 32, color: HEX.terracotta, fontFace: "+mj-lt" });
    txt(s, "Adaptive (ours)", { x: x + 0.35, y: 4.1, w: 3.1, h: 0.35, fontSize: 13, color: HEX.muted });
    txt(s, cmp[i][2], { x: x + 0.35, y: 4.45, w: 3.1, h: 0.85, fontSize: 44, bold: true, color: HEX.teal, fontFace: "+mj-lt" });
  }
  txt(s, "Also 11 preemptions instead of 88: less recomputation wasted.", { x: 0.6, y: 5.85, w: 12.1, h: 0.4, fontSize: 15, color: HEX.muted, italic: true });
  s.addNotes("Continuous batching's long prefill steps freeze all running generations: 256 millisecond hiccups. Our decode-first, knee-sized steps keep the gap at 32 milliseconds. Goodput is 2.8 times higher.");

  // 17 — Robustness across hardware
  s = add("CONTENT", "Results");
  s.addText("No single fixed chunk size works everywhere", { placeholder: "title" });
  const scn = [["a100_llama7b_chat", "A100 + 7B, chat, 5 req/s"], ["a100_llama7b_rag", "A100 + 7B, long prompts, 4 req/s"], ["l4_tinyllama_chat", "L4 + 1.1B, chat, 20 req/s"]];
  s.addChart(pres.charts.BAR, scn.map(([k, n]) => ({ name: n, labels: D.budget_labels, values: D.budget[k] })),
    Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 8.4, h: 5.2, barDir: "col", barGrouping: "clustered",
      chartColors: [HEX.teal, HEX.slate, HEX.ochre], barGapWidthPct: 70, showLegend: true, legendPos: "b",
      valAxisMinVal: 0, valAxisMaxVal: 100, showCatAxisTitle: true, catAxisTitle: "fixed token budget per step   →   adaptive", showValAxisTitle: true, valAxisTitle: "requests meeting SLO (%)" }));
  card(s, 9.4, 1.6, 3.3, 4.9, "robust card");
  txt(s, [
    { text: "Best fixed size", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "256 on the A100, 1024 on the L4.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Wrong choice", options: { bold: true, color: HEX.terracotta, breakLine: true } },
    { text: "loses up to 96 points of SLO.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Adaptive", options: { bold: true, color: HEX.teal, breakLine: true } },
    { text: "matches or beats the best in all three, with zero tuning: 84.5%, 35.5%, 99.7%." },
  ], { x: 9.7, y: 1.9, w: 2.8, h: 4.4, fontSize: 16 });
  s.addNotes("This is why the batching must be adaptive. The knee depends on the ratio of compute to memory bandwidth of the GPU and on the model size. A setting tuned for one deployment is badly wrong for another.");

  // 18 — Ablation
  s = add("CONTENT", "Results");
  s.addText("Which mechanism matters? (ablation)", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "SLO met (%)", labels: D.abl_labels.slice().reverse(), values: D.abl_slo.slice().reverse() }],
    Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 7.6, h: 5.2, barDir: "bar", chartColors: [HEX.teal], showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false, barGapWidthPct: 50, valAxisMinVal: 0, valAxisMaxVal: 100,
      showTitle: true, title: "Requests meeting SLO at 5 req/s (%), mean of 3 seeds", titleFontSize: 13, titleColor: HEX.ink }));
  const ab = [
    ["Knee controller is the big win", "Replace it with AIMD: 90.7 → 21.4%. With fixed 512: 39.4%."],
    ["SJF + aging adds ~3 points", "FCFS ordering: 87.3%."],
    ["Memory reserve is a trade-off", "Remove it: +2 points SLO, but 3.6× more preemptions."],
    ["Robust to a wrong model", "30% wrong compute estimate: still 86.2%."],
  ];
  txt(s, ab.flatMap((p, k) => [{ text: p[0], options: { bold: true, color: C.text2, breakLine: true } },
    { text: p[1], options: { color: HEX.muted, breakLine: k < 3, fontSize: 15 } }]),
    { x: 8.6, y: 1.6, w: 4.1, h: 5.0, fontSize: 17, paraSpaceAfter: 9 });
  s.addNotes("We switched off one mechanism at a time. The knee-based sizing matters most. Catch-up mode shows no gain here because this scenario is memory-bound; it matters on the L4. The memory reserve costs a little SLO but saves a lot of recomputation, which matters more on real hardware.");

  // 19 — Real GPU engine
  s = add("CONTENT", "Results");
  s.addText("Beyond simulation: a real GPU engine", { placeholder: "title" });
  const gp = [
    [L.LuServer, "From-scratch GPT-2", "Loads real HuggingFace weights; one forward pass runs prompt chunks and decodes of many requests together (ragged batch)."],
    [L.LuLayers, "Paged attention in PyTorch", "K/V stored as [layer, block, slot, head, dim]; each request's cache gathered through its block table."],
    [L.LuCircleCheck, "Verified correct", "Batched, chunked and preempted serving produce exactly the same tokens as one-by-one decoding (24 tests pass)."],
    [L.LuFlaskConical, "Profiler calibrates the model", "Times prefill and decode on your GPU, fits FLOP/s and bandwidth, feeds the adaptive scheduler."],
  ];
  for (let i = 0; i < 4; i++) {
    const y = 1.45 + i * 1.3;
    await iconCircle(s, gp[i][0], 0.7, y + 0.15, 0.8, HEX.white, HEX.teal, "gpu " + (i + 1));
    txt(s, gp[i][1], { x: 1.75, y: y + 0.1, w: 5.8, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    txt(s, gp[i][2], { x: 1.75, y: y + 0.55, w: 5.8, h: 0.75, fontSize: 14, color: HEX.ink });
  }
  card(s, 8.0, 1.6, 4.7, 4.9, "code card", "22302E");
  txt(s, [
    { text: "# on Colab / lab GPU", options: { color: "8FB3A8", breakLine: true } },
    { text: "pip install torch transformers", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "python -m adaptbatch.gpu.profile \\", options: { breakLine: true } },
    { text: "   --model gpt2", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "python -m adaptbatch.gpu.run_real \\", options: { breakLine: true } },
    { text: "   --scheduler all --rate 20", options: { breakLine: true } },
  ], { x: 8.3, y: 1.9, w: 4.2, h: 4.3, fontSize: 14, fontFace: "Courier New", color: "E8EFEC" });
  s.addNotes("The simulator lets us run big experiments, but we also built a real engine. HuggingFace generate can't do continuous batching, so we wrote GPT-2 ourselves with paged attention. Tests prove the output is identical to normal decoding, even after a request is preempted and recomputed.");

  // 20 — Learnings & limitations
  s = add("CONTENT", "Results");
  s.addText("What we learned, and what's next", { placeholder: "title" });
  const cols = [
    ["Learnings", HEX.teal, ["Decode is memory-bound: batching is about bandwidth", "KV memory, not compute, caps the batch", "Measure goodput, not just throughput", "The best batch size moves every step"]],
    ["Limitations", HEX.terracotta, ["Main results are simulated (roofline model)", "Gather-based attention, not a fused kernel", "Single GPU; recompute only, no CPU swap", "Synthetic lengths, not a real trace"]],
    ["Future work", HEX.slate, ["Run the GPU engine on A100 / T4 and compare", "Learned length predictor from the prompt", "Prefix caching and multi-GPU", "Replay ShareGPT / Azure traces"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.8, 4.2, "col " + (i + 1));
    s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: 1.83, w: 0.3, h: 0.3, fill: { color: cols[i][1] }, line: { color: cols[i][1] }, objectName: "col dot " + (i + 1) });
    txt(s, cols[i][0], { x: x + 0.8, y: 1.72, w: 2.8, h: 0.5, fontSize: 20, bold: true, color: C.text2, valign: "middle" });
    txt(s, cols[i][2].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < 3 } })),
      { x: x + 0.35, y: 2.5, w: 3.2, h: 3.7, fontSize: 15, paraSpaceAfter: 10, color: HEX.ink });
  }
  s.addNotes("Be honest about limitations in the viva; examiners respect it.");

  // 21 — Conclusion
  pres.addSection({ title: "Conclusion" });
  s = add("TITLE_DARK", "Conclusion");
  s.addText("Batch to the knee, schedule by need", { placeholder: "title" });
  s.addText("+29% load at the same SLO  ·  2.8× goodput  ·  8× smaller token stalls  ·  zero tuning", { placeholder: "body" });
  for (let i = 0; i < 3; i++) {
    const x = 0.8 + i * 2.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.3, w: 2.35, h: 0.62, rectRadius: 0.31,
      fill: { color: "2C5D59" }, line: { color: "3F726D", width: 0.75 }, objectName: "member pill end " + (i + 1) });
    txt(s, names[i], { x, y: 5.3, w: 2.35, h: 0.62, align: "center", valign: "middle", fontSize: 16, color: C.background1, bold: true });
  }
  txt(s, "Thank you  ·  Questions?", { x: 0.8, y: 6.3, w: 8, h: 0.5, fontSize: 18, color: "B9D3CC" });
  s.addImage({ data: await icon(L.LuSprout, "2F6863", 512), x: 10.2, y: 4.3, w: 2.4, h: 2.4, objectName: "decor sprout", altText: "sprout" });
  s.addNotes("Summarise in one sentence: we fill each GPU step up to the point where it stops being free, and we let short jobs go first without starving long ones.");

  await pres.writeFile({ fileName: "Team1_Project14_Adaptive_Batching.pptx" });
  await applyTheme("Team1_Project14_Adaptive_Batching.pptx", THEME);
  console.log("ok");
})();
