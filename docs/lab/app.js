"use strict";
// Renders docs/lab/data.js, which build_lab.py writes from real run directories.
(() => {
const { runs, deployment } = window.LAB;
const main = document.getElementById("main"), tip = document.getElementById("tip");
const LEVELS = ["Irrelevant", "Weakly relevant", "Partially relevant", "Fully relevant"];
const NAMES = { base: "Untrained", label: "Labels only", sft: "SFT", dpo: "DPO", grpo: "GRPO", grpo_no_dpo: "GRPO without DPO", sft_weighted: "SFT, label ×33", dpo_weighted: "DPO after ×33", grpo_weighted: "GRPO after ×33", teacher: "Teacher" };
const ORDER = Object.keys(NAMES);
const METRICS = {
  macro_f1: ["Macro-F1", "Averages the F1 of the four levels, so rare levels count as much as common ones."],
  auc: ["AUC", "How well the model's confidence in level 3 ranks fully relevant products above the rest. 0.5 is chance."],
  accuracy: ["Accuracy", "Share of rows where the model picks exactly the human's level."],
};
const state = { run: runs[0].id, metric: "macro_f1", stage: "sft", filter: "all", level: "", query: "", pick: 0, why: 0 };

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const f3 = (v) => v.toFixed(3), pct = (v) => `${Math.round(100 * v)}%`, count = (v) => v.toLocaleString("en-US");
const signed = (v) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(3);
const run = () => runs.find((r) => r.id === state.run);
const nameOf = (r, m) => r.names?.[m] ?? NAMES[m];
const modelsOf = (r) => ORDER.filter((m) => r.models[m]);
const options = (pairs, value) => pairs.map(([v, t]) => `<option value="${esc(v)}"${String(v) === String(value) ? " selected" : ""}>${esc(t)}</option>`).join("");
const table = (head, rows, numeric = 1) => `<div class="scroll"><table><thead><tr>${head.map((h, i) => `<th scope="col"${i >= numeric ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead>
  <tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td${i >= numeric ? ' class="num"' : ""}>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
const asTable = (html) => `<details><summary>Show as a table</summary>${html}</details>`;
const runPicker = () => (runs.length < 2 ? "" : `<label class="field">Experiment<select data-set="run">${options(runs.map((r) => [r.id, `${r.title}, ${r.date}`]), state.run)}</select></label>`);

function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * power).find((s) => s >= raw), out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-6; k++) out.push(+(k * step).toPrecision(10));
  return out;
}
const narrow = () => innerWidth <= 860;
const width = (share) => Math.max(300, Math.min(1090, main.clientWidth - (innerWidth > 860 ? 80 : 32)) * share - 50);

/* Results */
function forest(r, metric) {
  const models = modelsOf(r), W = width(1), small = W < 560, left = small ? 118 : 168, right = small ? 48 : 64, row = 40, top = 26;
  const H = top + models.length * row, all = models.flatMap((m) => r.models[m].interval[metric]);
  const marks = ticks(Math.min(...all) - 0.01, Math.max(...all) + 0.01, small ? 3 : 6);
  const lo = Math.min(marks[0], ...all) - 0.01, hi = Math.max(marks.at(-1), ...all) + 0.01;
  const x = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right), ref = r.models.label[metric];
  return `<svg viewBox="0 0 ${W} ${H + 30}" role="img" aria-label="${METRICS[metric][0]} of each model with 95% intervals">
    ${marks.map((t) => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H}"/><text x="${x(t)}" y="${H + 20}" text-anchor="middle">${t.toFixed(2)}</text>`).join("")}
    <line class="ref" x1="${x(ref)}" x2="${x(ref)}" y1="${top}" y2="${H}"/><text x="${x(ref)}" y="14" text-anchor="middle">Labels only, ${f3(ref)}</text>
    ${models.map((m, i) => {
      const s = r.models[m], y = top + i * row + row / 2, [a, b] = s.interval[metric], color = m === "label" || m === "base" || m === "teacher" ? "var(--context)" : "var(--green)";
      const versus = s.vs_baseline ? `\nAgainst labels only: ${signed(s[metric] - ref)} (${signed(s.vs_baseline[metric][0])} to ${signed(s.vs_baseline[metric][1])})` : "";
      return `<text class="name" x="0" y="${y + 5}">${nameOf(r, m)}</text>
        <line x1="${x(a)}" x2="${x(b)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2" stroke-linecap="round"/>
        <circle cx="${x(s[metric])}" cy="${y}" r="6" fill="${color}" stroke="var(--card)" stroke-width="2"/>
        <text class="value" x="${W}" y="${y + 5}" text-anchor="end">${f3(s[metric])}</text>
        <rect class="hit" x="0" y="${y - row / 2}" width="${W}" height="${row}" data-tip="${esc(`${nameOf(r, m)}: ${f3(s[metric])}\n95% interval ${f3(a)} to ${f3(b)}${versus}`)}"/>`;
    }).join("")}</svg>`;
}
function mix(r) {
  const total = r.sizes.test, line = (name, counts, cls = "") => `<div class="${cls}">${esc(name)}</div><div class="stack" role="img" aria-label="${esc(name)}: ${counts.map((n, i) => `${LEVELS[i]} ${pct(n / total)}`).join(", ")}">${counts
    .map((n, i) => (n ? `<span style="flex:${n} 0 0;background:var(--r${i});${n / total < 0.075 ? "padding:0;" : ""}${i < 2 ? "color:var(--ink)" : ""}" data-tip="${esc(`${name}\n${LEVELS[i]}: ${count(n)} rows, ${(100 * n / total).toFixed(1)}%`)}">${n / total < 0.075 ? "" : pct(n / total)}</span>` : "")).join("")}</div>`;
  const list = (o) => LEVELS.map((_, i) => o[i]);
  return `<ul class="legend">${LEVELS.map((l, i) => `<li><i style="background:var(--r${i})"></i>${i} ${l}</li>`).join("")}</ul>
    <div class="mix">${line("Human labels", list(r.test_labels), "human")}<div class="rule"></div>${modelsOf(r).map((m) => line(nameOf(r, m), list(r.models[m].predicted))).join("")}</div>
    ${asTable(table(["Judged by", ...LEVELS], [["Human labels", ...list(r.test_labels).map(count)], ...modelsOf(r).map((m) => [nameOf(r, m), ...list(r.models[m].predicted).map(count)])]))}`;
}
function results() {
  const r = run(), m = state.metric;
  return `<h1>${esc(r.headline)}</h1>
  <p class="lede">Each model reads a search query and a product and picks one of four relevance levels. ${esc(r.student)} learned from ${count(r.sizes.train)} human-labelled pairs and is scored on ${count(r.sizes.test)} others.</p>
  <div class="bar">${runPicker()}<div class="seg" role="group" aria-label="Metric">${Object.entries(METRICS).map(([k, [t]]) => `<button data-set="metric" value="${k}" aria-pressed="${k === m}">${t}</button>`).join("")}</div></div>
  <section class="card"><h2>${METRICS[m][0]} by model</h2><p class="sub">${METRICS[m][1]} Lines show 95% intervals. Training stages with reasoning are green. The teacher is ${esc(r.teacher)}, used as it is.</p>${forest(r, m)}
    ${asTable(table(["Model", "Macro-F1", "AUC", "Accuracy", "95% interval, macro-F1", "Difference to labels only"], modelsOf(r).map((k) => { const s = r.models[k]; return [nameOf(r, k), f3(s.macro_f1), f3(s.auc), f3(s.accuracy), s.interval.macro_f1.map(f3).join(" to "), s.vs_baseline ? s.vs_baseline.macro_f1.map(signed).join(" to ") : "baseline"]; })))}</section>
  <section class="card"><h2>What this run shows</h2><ul class="findings">${r.findings.map((t) => `<li>${esc(t)}</li>`).join("")}</ul><p class="sub" style="margin:14px 0 0">${esc(r.caveat)}</p></section>
  <section class="card"><h2>Which levels each model picks</h2><p class="sub">A good model's bar resembles the human one. Two models can score the same AUC and still pick very different levels.</p>${mix(r)}</section>`;
}

/* Training */
const PLOTS = {
  supervised: [["Loss", "loss", "eval_loss"], ["Next-token accuracy", "token_acc", "eval_token_acc"]],
  dpo: [["Loss", "loss", "eval_loss"], ["Reward gap between right and wrong answers", "rewards/margins", "eval_rewards/margins"], ["Pairs ranked correctly", "rewards/accuracies", "eval_rewards/accuracies"]],
  grpo: [["Share of sampled answers with the right level", "reward", null], ["Distance from the starting model (KL)", "kl", null]],
};
const EXPLAIN = {
  label: "Learns the human level only. Every other stage has to beat this.",
  sft: "Learns the human level, then the teacher's explanation of it.",
  sft_weighted: "The same as SFT, but the level counts 33 times as much in the loss. Its loss is therefore not comparable with SFT's.",
  dpo: "Learns to prefer the SFT model's right answers over its wrong ones. A positive validation gap means that this carries over to new rows.",
  grpo: "Samples eight answers per question and reinforces those with the right level.",
  grpo_no_dpo: "The same as GRPO, but started from SFT instead of DPO.",
  dpo_weighted: "The same as DPO, but started from the SFT model with the label counted 33 times, and trained on that model's own answers.",
  grpo_weighted: "The same as GRPO, but started from the DPO model after the label counted 33 times in SFT.",
};
function smooth(points) { let s = points[0][1]; return points.map(([x, y]) => [x, (s = 0.8 * s + 0.2 * y)]); }
function lines(series, steps) {
  const W = width(innerWidth > 860 ? 0.5 : 1), H = 230, left = 50, bottom = 40, top = 10, right = 12;
  const ys = series.flatMap((s) => s.points.map((p) => p[1])), lo0 = Math.min(...ys), hi0 = Math.max(...ys);
  const marks = ticks(lo0 > 0 && lo0 < 0.5 * hi0 ? 0 : lo0, hi0, 4), lo = Math.min(marks[0], lo0), hi = Math.max(marks.at(-1), hi0);
  const x = (v) => left + (v / steps) * (W - left - right), y = (v) => top + (1 - (v - lo) / (hi - lo || 1)) * (H - top - bottom);
  const path = (p) => p.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)} ${y(b).toFixed(1)}`).join("");
  const all = [...new Set(series.flatMap((s) => (s.quiet ? [] : s.points.map((p) => p[0]))))].sort((a, b) => a - b);
  const shown = series.filter((s) => !s.quiet || series.length === 2 && s.quiet);
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.map((s) => s.name).join(" and "))} over ${steps} steps">
    ${marks.map((t) => `<line class="grid" x1="${left}" x2="${W - right}" y1="${y(t)}" y2="${y(t)}"/><text x="${left - 8}" y="${y(t) + 4}" text-anchor="end">${+t.toPrecision(3)}</text>`).join("")}
    ${ticks(0, steps, 4).filter(Number.isInteger).map((t) => `<text x="${x(t)}" y="${H - bottom + 18}" text-anchor="middle">${t}</text>`).join("")}
    <text x="${(left + W - right) / 2}" y="${H - 4}" text-anchor="middle">Training step</text>
    ${series.map((s) => `<path d="${path(s.points)}" fill="none" stroke="${s.color}" stroke-width="${s.quiet ? 1.5 : 2}" stroke-linejoin="round" ${s.quiet ? 'opacity=".35"' : ""}/>${s.dots ? s.points.map(([a, b]) => `<circle cx="${x(a)}" cy="${y(b)}" r="4.5" fill="${s.color}" stroke="var(--card)" stroke-width="2"/>`).join("") : ""}`).join("")}
    ${all.map((a, i) => { const from = i ? (x(all[i - 1]) + x(a)) / 2 : left, to = i < all.length - 1 ? (x(a) + x(all[i + 1])) / 2 : W - right;
      const text = shown.map((s) => { const p = s.points.find((q) => q[0] === a); return p ? `\n${s.name}: ${+p[1].toPrecision(3)}` : ""; }).join("");
      return `<rect class="hit" x="${from}" y="${top}" width="${Math.max(0, to - from)}" height="${H - top - bottom}" data-line="${x(a)}" data-tip="${esc(`Step ${a}${text}`)}"/>`; }).join("")}
    <line class="cross" x1="0" x2="0" y1="${top}" y2="${H - bottom}" stroke="var(--ink-2)" visibility="hidden" pointer-events="none"/></svg>`;
}
function training() {
  const r = run(), stages = ORDER.filter((s) => r.training[s]);
  if (!r.training[state.stage]) state.stage = stages[0];
  const s = state.stage, t = r.training[s], kind = s.startsWith("grpo") ? "grpo" : s.startsWith("dpo") ? "dpo" : "supervised";
  return `<h1>How each stage learned</h1><p class="lede">Curves from the training logs. A falling training loss alone does not mean better judgements, so check them against the results.</p>
  <div class="bar">${runPicker()}<div class="seg" role="group" aria-label="Stage">${stages.map((k) => `<button data-set="stage" value="${k}" aria-pressed="${k === s}">${nameOf(r, k)}</button>`).join("")}</div></div>
  <p class="sub">${EXPLAIN[s]}</p>
  <dl class="stats"><div><dt>Steps</dt><dd>${count(t.steps)}</dd></div><div><dt>Training time</dt><dd>${esc(t.time)}</dd></div><div><dt>Peak GPU memory</dt><dd>${t.memory_gib.toFixed(1)} GiB</dd></div><div><dt>Hardware</dt><dd>${esc(r.hardware)}</dd></div></dl>
  <div class="cols">${PLOTS[kind].filter(([, k]) => t.series[k]).map(([title, a, b]) => {
    const raw = t.series[a], valid = b && t.series[b], noisy = kind === "grpo" && raw.length > 12;
    const series = noisy ? [{ name: "Each step", points: raw, color: "var(--green)", quiet: true }, { name: "Smoothed", points: smooth(raw), color: "var(--green)" }]
      : [{ name: "Training", points: raw, color: "var(--green)" }, ...(valid ? [{ name: "Validation", points: valid, color: "var(--violet)", dots: true }] : [])];
    return `<section class="card"><h2>${title}</h2>${series.length > 1 ? `<ul class="legend">${series.map((q) => `<li><i class="dash" style="border-color:${q.color};${q.quiet ? "opacity:.35" : ""}"></i>${q.name}</li>`).join("")}</ul>` : ""}${lines(series, t.steps)}
      ${asTable(table(["Step", ...(noisy ? ["Value"] : series.map((q) => q.name))], [...new Set([...raw, ...(valid || [])].map((p) => p[0]))].sort((p, q) => p - q).map((step) => [step, ...(valid ? [raw, valid] : [raw]).map((q) => { const p = q.find((v) => v[0] === step); return p ? p[1] : ""; })])))}</section>`;
  }).join("")}</div>`;
}

/* Compare outputs */
const best = (p) => p.indexOf(Math.max(...p));
const FILTERS = {
  all: ["All pairs", () => true],
  split: ["Trained models disagree", (e) => new Set(ORDER.filter((m) => e.p[m] && m !== "base" && m !== "teacher").map((m) => best(e.p[m]))).size > 1],
  weight: ["Right only with label ×33 in SFT", (e) => e.p.sft && e.p.sft_weighted && best(e.p.sft) !== e.label && best(e.p.sft_weighted) === e.label],
  fixed: ["SFT wrong, GRPO right", (e) => e.p.sft && e.p.grpo && best(e.p.sft) !== e.label && best(e.p.grpo) === e.label],
  broken: ["SFT right, GRPO wrong", (e) => e.p.sft && e.p.grpo && best(e.p.sft) === e.label && best(e.p.grpo) !== e.label],
  hard: ["Every model wrong", (e) => Object.values(e.p).every((p) => best(p) !== e.label)],
};
function matches(r) {
  const q = state.query.trim().toLowerCase();
  return r.examples.filter((e) => FILTERS[state.filter][1](e) && (state.level === "" || e.label === +state.level) && (!q || `${e.query} ${e.item_title}`.toLowerCase().includes(q)));
}
function judge(r, e) {
  const cell = (p, i) => { const on = i === e.label ? "on" : "", strong = p[i] >= 80;
    return `<td class="${on} ${best(p) === i ? "top" : ""}" style="background:color-mix(in srgb, var(--r2) ${p[i]}%, #eef1ea);color:${strong ? "#fff" : "var(--ink)"}">${p[i]}%</td>`; };
  return `<table class="judge"><colgroup><col class="who"><col span="4"></colgroup><thead><tr><td></td>${LEVELS.map((l, i) => `<th scope="col" class="${i === e.label ? "on" : ""}">${narrow() ? `<abbr title="${l}">${i}</abbr>` : l}${i === e.label ? `<br>${narrow() ? "Human" : "Human's choice"}` : ""}</th>`).join("")}</tr></thead>
    <tbody>${ORDER.filter((m) => e.p[m]).map((m) => `<tr><th scope="row">${nameOf(r, m)}</th>${[0, 1, 2, 3].map((i) => cell(e.p[m], i)).join("")}</tr>`).join("")}</tbody></table>
    <p class="verdict">Each row is one model's confidence in the four levels. The framed column is the human's choice; bold is the model's.${narrow() ? ` ${LEVELS.map((l, i) => `${i}: ${l.toLowerCase()}`).join(", ")}.` : ""}</p>`;
}
function pairCard(r) {
  const found = matches(r);
  if (!found.length) return `<section class="card"><p class="empty">No pair matches. Clear the search or choose another filter.</p></section>`;
  state.pick = Math.max(0, Math.min(state.pick, found.length - 1));
  const e = found[state.pick];
  return `<section class="card"><div class="pair"><dl><dt>Search query</dt><dd class="query" lang="zh">${esc(e.query)}</dd><dt>Product</dt><dd class="title" lang="zh">${esc(e.item_title)}</dd>
      ${e.brand && e.brand !== "无品牌" ? `<dt>Brand</dt><dd lang="zh">${esc(e.brand)}</dd>` : ""}${e.attr_value ? `<dt>Attributes</dt><dd lang="zh">${esc(e.attr_value.replaceAll(",", "，"))}</dd>` : ""}</dl><div>${judge(r, e)}</div></div>
    <div class="bar" style="margin:20px 0 0;align-items:center"><button class="plain" data-move="-1"${state.pick ? "" : " disabled"}>Previous pair</button><button class="plain" data-move="1"${state.pick < found.length - 1 ? "" : " disabled"}>Next pair</button><span class="sub" style="margin:0">Pair ${state.pick + 1} of ${found.length}</span></div></section>`;
}
function whyCard(r) {
  const e = r.explanations[state.why];
  const answer = (title, text, cls = "") => `<div class="answer ${cls}" lang="zh"><h3 lang="en">${title}</h3>${text.split("\n").map((l) => `<p>${esc(l)}</p>`).join("")}</div>`;
  return `<section class="card"><h2>How the student explains itself</h2><p class="sub">The teacher explains the human's level. The SFT model then answers the same question several times. Right answers and wrong ones become the DPO pairs.</p>
    <label class="field" style="max-width:520px">Training pair<select data-set="why">${options(r.explanations.map((x, i) => [i, `${x.query} (${LEVELS[x.label].toLowerCase()})`]), state.why)}</select></label>
    <p style="margin:14px 0 0" lang="zh">${esc(e.item_title)}</p>
    <div class="answers">${answer(`Teacher, given level ${e.label}`, e.teacher, "teacher")}${e.student.map((t) => answer(+t[0] === e.label ? `Right: ${t[0]}` : `Wrong: ${esc(t[0])}`, t.split("\n").slice(1).join("\n"))).join("")}</div></section>`;
}
function compare() {
  const r = run();
  return `<h1>Same pair, every model</h1><p class="lede">${count(r.examples.length)} random pairs from the ${count(r.sizes.test)} test rows. None of them was used for training.</p>
  <div class="bar">${runPicker()}<label class="field">Show<select data-set="filter">${options(Object.entries(FILTERS).filter(([k]) => k !== "weight" || r.models.sft_weighted).map(([k, [t]]) => [k, t]), state.filter)}</select></label>
    <label class="field">Human's level<select data-set="level">${options([["", "Any"], ...LEVELS.map((l, i) => [i, l])], state.level)}</select></label>
    <label class="field">Find in query or product<input type="search" data-live="query" value="${esc(state.query)}" placeholder="连衣裙"></label></div>
  <div id="pair">${pairCard(r)}</div><div id="why">${whyCard(r)}</div>`;
}

/* Deployment */
const short = (d) => `${d.model.includes("7B") ? "7B" : "0.5B"} ${{ awq: "AWQ Int4", "gptq-int4": "GPTQ Int4", "gptq-int8": "GPTQ Int8", none: "FP16" }[d.quantization]}${d.attention === "flash_attention_2" ? ", FlashAttention2" : ""}`;
function bars(rows, key, unit, limit) {
  const W = width(innerWidth > 860 ? 0.5 : 1), tight = narrow(), left = tight ? 1 : 184, right = 52, row = tight ? 48 : 34, top = limit ? 24 : 6, H = top + rows.length * row, hi = Math.max(...rows.map((d) => d[key]), limit || 0);
  const w = (v) => (v / hi) * (W - left - right);
  return `<svg viewBox="0 0 ${W} ${H + 4}" role="img" aria-label="${unit} by configuration">${rows.map((d, i) => { const y = top + i * row + (tight ? 22 : 8), n = Math.max(3, w(d[key]));
    return `<text x="0" y="${tight ? y - 5 : y + 14}" style="fill:var(--ink)">${esc(short(d))}</text><path d="M${left} ${y}h${n - Math.min(4, n)}q4 0 4 4v10q0 4 -4 4h-${n - Math.min(4, n)}z" fill="var(--green)"/><text class="value" x="${left + n + 7}" y="${y + 14}">${count(+d[key].toPrecision(d[key] < 100 ? 3 : 5))}</text>
      <rect class="hit" x="0" y="${top + i * row}" width="${W}" height="${row}" data-tip="${esc(`${short(d)}\n${unit}: ${count(d[key])}`)}"/>`; }).join("")}
    ${tight ? "" : `<line class="axis" x1="${left}" x2="${left}" y1="${top}" y2="${H}"/>`}${limit ? `<line class="ref" x1="${left + w(limit)}" x2="${left + w(limit)}" y1="${top}" y2="${H}"/><text x="${left + w(limit)}" y="14" text-anchor="end">Physical memory, ${count(limit)}</text>` : ""}</svg>`;
}
function deploy() {
  const all = deployment.runs, ran = all.filter((d) => d.decode_tps), cell = (d, t) => (d.status === "succeeded" ? `${(100 * d.tasks[t]).toFixed(1)}%` : "not completed");
  return `<h1>Running models on an 8 GB graphics card</h1><p class="lede">Measured on ${deployment.date} on a local RTX 3060 with Qwen2.5 Instruct models: one request at a time, 128 prompt tokens, 50 output tokens. These are base models, not the relevance models of this project.</p>
  <div class="cols"><section class="card"><h2>Output speed</h2><p class="sub">Tokens per second, median of three repetitions.</p>${bars(ran, "decode_tps", "Tokens per second")}</section>
    <section class="card"><h2>Peak GPU memory</h2><p class="sub">MiB, including loading. 7B GPTQ Int8 went past the card's memory and slowed to 2.9 tokens per second.</p>${bars(ran, "peak_mb", "Peak MiB", 8192)}</section></div>
  <section class="card"><h2>Task accuracy</h2><p class="sub">First 32 examples of each task, so differences of a few points are noise.</p>${table(["Configuration", "ARC-Challenge", "HellaSwag", "PIQA", "Prompt tokens/s", "Output tokens/s", "Peak MiB"], all.map((d) => [esc(short(d)), ...["arc_challenge", "hellaswag", "piqa"].map((t) => cell(d, t)), ...["prefill_tps", "decode_tps", "peak_mb"].map((k) => (d[k] ? count(d[k]) : "–"))]))}
    <p class="sub" style="margin:14px 0 0">7B FP16 was not loaded: its weights alone need 14.19 GiB.</p></section>`;
}

/* All experiments */
function experiments() {
  const rows = [
    ...runs.map((r) => [r.date, `<a href="#results" data-run="${r.id}">Search relevance, ${esc(r.title)}</a>`, esc(r.student), esc(r.hardware), esc(r.headline)]),
    ["2026-12-26", "Synthetic product copy", "Qwen2.5-0.5B", "Colab T4", "Ran end to end, but learned to invent prices"],
    ["2026-10-22", '<a href="#deployment">Quantized inference</a>', "Qwen2.5 0.5B and 7B", "RTX 3060 8 GB", "8 of 10 configurations completed"],
    ["2026-10-21", "First GRPO check", "Qwen2.5-0.5B", "RTX 3060 8 GB", "Three updates; showed that the code runs"],
    ["2026-10-20", "First SFT and DPO checks", "Qwen2.5-0.5B", "RTX 3060 8 GB", "Two steps each; showed that the code runs"],
  ];
  return `<h1>All experiments</h1><p class="lede">Newest first. Full records are in <a href="https://github.com/atlasmarkz/ecom-posttrain/tree/main/docs/verification">docs/verification</a>.</p><section class="card">${table(["Date", "Experiment", "Model", "Hardware", "Outcome"], rows.map(([date, ...rest]) => [`<span class="date">${date}</span>`, ...rest]), 9)}</section>`;
}

/* Page wiring */
const PAGES = { results: [results, "Results"], training: [training, "Training"], compare: [compare, "Compare outputs"], deployment: [deploy, "Deployment"], runs: [experiments, "All experiments"] };
const page = () => (PAGES[location.hash.slice(1)] ? location.hash.slice(1) : "results");
function render() {
  main.innerHTML = PAGES[page()][0]();
  document.title = `${PAGES[page()][1]} | Ecom Posttrain Lab`;
  for (const a of document.querySelectorAll("nav a")) a.hash.slice(1) === page() ? (a.setAttribute("aria-current", "page"), narrow() && a.scrollIntoView({ block: "nearest", inline: "center" })) : a.removeAttribute("aria-current");
  tip.hidden = true;
}
function set(key, value) {
  state[key] = value;
  if (["filter", "level", "query", "run"].includes(key)) state.pick = 0;
  if (key === "run") { state.why = 0; if (state.filter === "weight") state.filter = "all"; }
  if (key === "query") { document.getElementById("pair").innerHTML = pairCard(run()); return; }
  render();
  const again = [...main.querySelectorAll(`[data-set="${key}"]`)];
  (again.find((el) => el.value === String(value)) || again[0])?.focus({ preventScroll: true });
}
main.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-set]"), move = e.target.closest("[data-move]"), link = e.target.closest("[data-run]");
  if (b) set(b.dataset.set, b.value);
  if (link) { state.run = link.dataset.run; state.filter = "all"; }
  if (move) {
    state.pick += +move.dataset.move;
    document.getElementById("pair").innerHTML = pairCard(run());
    const same = main.querySelector(`[data-move="${move.dataset.move}"]`);
    (same.disabled ? main.querySelector("[data-move]:not(:disabled)") : same)?.focus({ preventScroll: true });
  }
});
main.addEventListener("change", (e) => e.target.matches("select[data-set]") && set(e.target.dataset.set, e.target.value));
main.addEventListener("input", (e) => e.target.dataset.live && set(e.target.dataset.live, e.target.value));
document.addEventListener("pointermove", (e) => {
  const el = e.target.closest?.("[data-tip]");
  document.querySelectorAll(".cross").forEach((c) => c.setAttribute("visibility", "hidden"));
  tip.hidden = !el;
  if (!el) return;
  tip.textContent = el.dataset.tip;
  if (el.dataset.line) { const c = el.ownerSVGElement.querySelector(".cross"); c.setAttribute("x1", el.dataset.line); c.setAttribute("x2", el.dataset.line); c.setAttribute("visibility", "visible"); }
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - box.width - 8)}px`;
  tip.style.top = `${e.clientY + 18 + box.height > innerHeight ? e.clientY - box.height - 12 : e.clientY + 18}px`;
});
addEventListener("hashchange", () => { render(); scrollTo(0, 0); main.focus({ preventScroll: true }); });
let timer, last = innerWidth;
addEventListener("resize", () => { if (innerWidth === last) return; last = innerWidth; clearTimeout(timer); timer = setTimeout(render, 120); });
render();
})();
