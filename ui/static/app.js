/* SemEval-SV Workbench UI (XSS-safe DOM construction & interactive SVG visualizations) */
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  overview: null,
  ablations: null,
  activeTab: "overview",
  selectedWord: "motiv",
  usagesPage: {
    word: "motiv",
    period: "all",
    outcome: "all",
    fold: "all",
    query: "",
    offset: 0,
    limit: 20,
    total: 0,
  },
  wordCache: new Map(),
  taskWord: "motiv",
  taskCache: new Map(),
};

const tooltip = (() => {
  const node = document.createElement("div");
  node.className = "chart-tooltip hidden";
  document.body.appendChild(node);
  return node;
})();

function showTooltip(event, lines) {
  tooltip.replaceChildren();
  lines.forEach((line, idx) => {
    const row = document.createElement(idx === 0 ? "strong" : "div");
    row.textContent = line;
    if (idx === 0) {
      row.style.display = "block";
      row.style.marginBottom = "2px";
    }
    tooltip.appendChild(row);
  });
  tooltip.classList.remove("hidden");
  const pad = 12;
  const rect = tooltip.getBoundingClientRect();
  const left = Math.min(window.innerWidth - rect.width - pad, event.clientX + 14);
  const top = Math.min(window.innerHeight - rect.height - pad, event.clientY + 14);
  tooltip.style.left = `${Math.max(pad, left)}px`;
  tooltip.style.top = `${Math.max(pad, top)}px`;
}

function hideTooltip() {
  tooltip.classList.add("hidden");
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (child) node.appendChild(child);
  }
  return node;
}

function fmtPct(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function fmtNum(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

function showAlert(message) {
  const box = document.getElementById("global-alert");
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function buildKwicFragment(text, start, end) {
  const frag = document.createDocumentFragment();
  const s = Math.max(0, Math.min(text.length, Number(start) || 0));
  const e = Math.max(s, Math.min(text.length, Number(end) || s));
  if (s > 0) frag.appendChild(document.createTextNode(text.slice(0, s)));
  if (e > s) {
    const mark = el("mark", { class: "kwic-mark", text: text.slice(s, e) });
    frag.appendChild(mark);
  }
  if (e < text.length) frag.appendChild(document.createTextNode(text.slice(e)));
  return frag;
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("semeval-sv-theme", theme);
  } catch {
    /* ignore storage errors */
  }
  const label = document.getElementById("theme-label");
  label.textContent = theme === "dark" ? "Light mode" : "Dark mode";
}

function initTheme() {
  let saved = "light";
  try {
    const stored = localStorage.getItem("semeval-sv-theme");
    if (stored === "dark" || stored === "light") saved = stored;
    else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) saved = "dark";
  } catch {
    /* default light */
  }
  setTheme(saved);
  document.getElementById("theme-toggle").addEventListener("click", () => {
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

// ═══════════════════════════════════════════════════════════════════════
// LANGUAGE TOGGLE  — EN / SV
// Swedish words are kept as-is in all data; this layer adds English
// glosses and UI annotations so non-Swedish readers can follow along.
// ═══════════════════════════════════════════════════════════════════════

/** English meanings & translated target definitions for every Swedish lemma */
const WORD_GLOSSES = {
  dumpa: {
    en: "dump / drop / ditch",
    ipa: "ˈdɵmpa",
    defEn: "Let something fall; put or lower down (also shifted colloquially to 'dump a partner' or 'dump prices/waste').",
    note: "Originally 'to let something drop'; expanded to colloquial 'dump' senses.",
  },
  exportera: {
    en: "to export",
    ipa: "ɛksporˈteːra",
    defEn: "Take/send a product out of one country (to another country).",
    note: "Commercial export of goods; sense has remained largely stable.",
  },
  fru: {
    en: "wife / Mrs.",
    ipa: "fruː",
    defEn: "Wife, spouse (regardless of social class).",
    note: "Shifted from upper-class title 'Lady/Mrs.' toward general 'wife'.",
  },
  fröken: {
    en: "Miss / female teacher or clerk",
    ipa: "ˈfrøːkɛn",
    defEn: "Married or unmarried working woman, especially in a school, shop, post office, or bank.",
    note: "Historical noble title 'Miss' → occupational title → faded in modern formal use.",
  },
  förort: {
    en: "suburb / outer district",
    ipa: "ˈfɶrɔrt",
    defEn: "An immigrant-dense urban district located outside the inner city; implicitly associated with Sweden's Million Programme housing.",
    note: "Neutral geographic 'suburb' → socio-political modern sense.",
  },
  herre: {
    en: "lord / gentleman / master",
    ipa: "ˈhɛrɛ",
    defEn: "Male upper-class person emphasizing privileges and high social status; distinguished/powerful man, magnate, aristocrat.",
    note: "Aristocratic 'lord/master' → polite 'gentleman' or general 'sir'.",
  },
  kvinna: {
    en: "woman",
    ipa: "ˈkvɪna",
    defEn: "General designation for the female sex or all women in a country / society (often singular definite 'kvinnan').",
    note: "Core sense stable; contextual register and discourse frequency evolved.",
  },
  motiv: {
    en: "motif / motive",
    ipa: "moˈtiːv",
    defEn: "Subject for artistic depiction in visual art and fiction.",
    note: "Artistic 'motif' vs. legal/psychological 'motive'.",
  },
  skär: {
    en: "bright / pure / pink / reef",
    ipa: "ʃæːr",
    defEn: "Clear, bright, sheer; pure, light and lovely; radiant white, fair-skinned.",
    note: "Highly polysemous: archaic 'pure/fair', colour 'pink', verb 'cuts', coastal 'reef'.",
  },
  suga: {
    en: "to suck / draw in",
    ipa: "ˈsɵːɡa",
    defEn: "Draw liquid or gas into the mouth via suction or deep inhalation; or dissolve/consume a solid in the mouth.",
    note: "Physical 'suck/absorb' → modern slang 'that sucks'.",
  },
};

/** Sense label explanations for Subtask 2 binary target-sense matching */
const SENSE_EN = {
  "0": "Gold Label 0 = Does NOT express the target sense",
  "1": "Gold Label 1 = Expresses the target sense",
};

const OUTCOME_FILTER_LABELS = {
  sv: {
    all: "All Outcomes",
    errors: "All Errors (FP + FN)",
    fp: "False Positives (FP)",
    fn: "False Negatives (FN)",
    tp: "True Positives (TP)",
    tn: "True Negatives (TN)",
    correct: "All Correct (TP + TN)",
  },
  en: {
    all: "All Outcomes",
    errors: "All Errors (Misclassified Target Sense)",
    fp: "False Positives — Predicted Target Sense (1), Gold is Other (0)",
    fn: "False Negatives — Predicted Other (0), Gold is Target Sense (1)",
    tp: "True Positives — Correctly Matched Target Sense (1)",
    tn: "True Negatives — Correctly Rejected Other Sense (0)",
    correct: "All Correct Predictions (TP + TN)",
  },
};

function formatWordOption(word) {
  const g = WORD_GLOSSES[word];
  return _langEN && g ? `${word} — ${g.en}` : word;
}

let _langEN = false;

/** Returns true when EN-gloss mode is active */
function isLangEN() { return _langEN; }

function refreshTranslatedControls() {
  ["corpus-word-select", "infer-word", "ret-word", "tasks-word-select"].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    Array.from(sel.options).forEach((opt) => {
      if (opt.value && opt.value !== "all" && WORD_GLOSSES[opt.value]) {
        opt.textContent = formatWordOption(opt.value);
      }
    });
  });

  const outcomeSel = document.getElementById("filter-outcome");
  if (outcomeSel) {
    const map = _langEN ? OUTCOME_FILTER_LABELS.en : OUTCOME_FILTER_LABELS.sv;
    Array.from(outcomeSel.options).forEach((opt) => {
      if (map[opt.value]) opt.textContent = map[opt.value];
    });
  }

  refreshEnWordPanel();
  if (document.getElementById("infer-word")?.value) {
    refreshInferenceStudioUI();
  }
}

/** Main toggle — applies/removes EN mode across all live DOM nodes */
function applyLangMode(en) {
  _langEN = en;
  document.body.classList.toggle("lang-en", en);
  const btn = document.getElementById("lang-toggle");
  if (btn) {
    btn.setAttribute("aria-pressed", en ? "true" : "false");
    const lbl = document.getElementById("lang-label");
    if (lbl) lbl.textContent = en ? "EN Glosses On" : "SV → EN";
    const flag = btn.querySelector(".lang-flag");
    if (flag) flag.textContent = en ? "🇬🇧" : "🇸🇪";
  }
  try { localStorage.setItem("semeval-sv-lang", en ? "en" : "sv"); } catch { /* ok */ }
  refreshTranslatedControls();
}

function initLang() {
  let saved = false;
  try {
    saved = localStorage.getItem("semeval-sv-lang") === "en";
  } catch { /* ok */ }
  applyLangMode(saved);
  document.getElementById("lang-toggle").addEventListener("click", () => {
    applyLangMode(!_langEN);
  });
}

/** Render (or update) the EN info panel inside the corpus word spotlight */
function refreshEnWordPanel() {
  const panel = document.getElementById("en-word-panel");
  if (!panel) return;
  const word = state.selectedWord;
  const g = WORD_GLOSSES[word];
  if (!g) { panel.textContent = ""; return; }
  panel.replaceChildren(
    el("strong", { text: `English Gloss for "${word}": ${g.en}` }),
    document.createTextNode(`  `),
    el("span", { class: "muted-text", text: `[/${g.ipa}/]` }),
    el("br"),
    el("span", { text: `Target definition (EN): ${g.defEn}` }),
    el("br"),
    el("span", { class: "muted-text", text: `Semantic change note: ${g.note}` }),
  );
}

/**
 * Returns an inline gloss chip for a Swedish word (shown only in EN mode).
 * Safe to include in any el() children list — hidden via CSS in SV mode.
 */
function glossChip(word) {
  const g = WORD_GLOSSES[word];
  if (!g) return null;
  return el("span", { class: "word-gloss", title: g.defEn, text: `EN: ${g.en}` });
}

/**
 * Builds an EN gloss bar for a concordance or retrieval card.
 */
function buildEnGlossBar(word, label) {
  const g = WORD_GLOSSES[word];
  if (!g) return null;
  const senseTip = SENSE_EN[String(label)] || (label !== undefined ? `Label: ${label}` : "");
  return el("div", { class: "en-gloss-bar" }, [
    el("span", { text: `EN: "${word}" = ${g.en}` }),
    el("span", { text: `  ·  Target sense: ${g.defEn}` }),
    senseTip ? el("span", { text: `  ·  ${senseTip}` }) : null,
  ]);
}

function switchTab(tabId, updateHash = true) {
  const valid = new Set(["overview", "tasks", "ablations", "corpus", "inference", "retrieval"]);
  const target = valid.has(tabId) ? tabId : "overview";
  state.activeTab = target;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    const active = btn.dataset.tab === target;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    const active = panel.id === `tab-${target}`;
    panel.classList.toggle("active", active);
    panel.hidden = !active;
  });
  document.getElementById("nav-rail").classList.remove("open");
  document.getElementById("mobile-nav-btn").setAttribute("aria-expanded", "false");
  if (updateHash && window.location.hash !== `#${target}`) {
    history.replaceState(null, "", `#${target}`);
  }
  if (target === "ablations" && !state.ablations) loadAblations();
  if (target === "corpus") ensureWordLoaded(state.selectedWord);
  if (target === "tasks" && state.overview) loadTaskWord(state.taskWord);
}

/* ---------- Overview Rendering & SVG Charts ---------- */

function renderOverview(data) {
  state.overview = data;
  const h = data.headline;
  renderTaskCards(data.tasks);

  // Badges & rail meta
  const badges = document.getElementById("verification-badges");
  badges.replaceChildren(
    el("span", { class: `badge ${h.group_leakage ? "badge-err" : "badge-ok"}`, text: h.group_leakage ? "Task 2 group overlap!" : "Task 2: groups disjoint" }),
    el("span", { class: `badge ${h.reference_status === "exact_match" ? "badge-ok" : "badge-warn"}`, text: `Replay: ${h.reference_status}` }),
    el("span", { class: "badge badge-accent", text: `${h.scope_note}` }),
  );
  document.getElementById("rail-scope-meta").textContent =
    `${h.rows} usages · ${h.near_duplicate_groups} dup groups · ${h.outer_folds}x${h.inner_folds} CV`;

  // KPIs
  const kpis = [
    {
      label: "Task 2 · Reference F1 (Seed 42)",
      value: fmtPct(h.official_f1_seed42),
      sub: `${h.model_name} · ${h.prediction_disagreements ?? 0} replay diffs`,
      highlight: true,
    },
    {
      label: "3-Seed Mean F1 (± SD)",
      value: `${fmtPct(h.official_f1_3seed_mean)} ± ${(Number(h.official_f1_3seed_std || 0) * 100).toFixed(2)}`,
      sub: "Seeds 42, 100, 2026 (grouped CV)",
    },
    {
      label: "Pooled Macro-F1 / Accuracy",
      value: `${fmtPct(h.pooled_macro_f1)} / ${fmtPct(h.accuracy)}`,
      sub: "Distinct secondary pooled metrics",
    },
    {
      label: "Calibration Rule",
      value: `Shrinkage ${Number(h.shrinkage).toFixed(2)}`,
      sub: `Full global cutoff ${fmtNum(h.global_threshold, 3)} + per-word OOF`,
    },
  ];
  const kpiHost = document.getElementById("overview-kpis");
  kpiHost.replaceChildren(
    ...kpis.map((k) =>
      el("div", { class: `kpi-card${k.highlight ? " highlight" : ""}` }, [
        el("div", { class: "kpi-label", text: k.label }),
        el("div", { class: "kpi-value", text: k.value }),
        el("div", { class: "kpi-sub", text: k.sub }),
      ]),
    ),
  );

  renderProgressionChart(data.progression);
  renderFoldsTable(data.folds);
  renderWordF1Chart(data.words);
  renderPeriodChart(data.periods);
  renderWordsSummaryTable(data.words);
  populateSelectors(data);
}

function renderProgressionChart(items) {
  const host = document.getElementById("progression-chart");
  const w = 680;
  const barH = 26;
  const gap = 10;
  const ml = 235;
  const mr = 72;
  const mt = 14;
  const mb = 28;
  const innerW = w - ml - mr;
  const h = mt + mb + items.length * (barH + gap);

  const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Phase-by-phase Official F1 Progression" });
  [0.2, 0.4, 0.6, 0.8].forEach((tick) => {
    const x = ml + tick * innerW;
    svg.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: h - mb, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
    const lbl = svgEl("text", { x, y: h - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11, class: "mono-text" });
    lbl.textContent = `${Math.round(tick * 100)}%`;
    svg.appendChild(lbl);
  });

  items.forEach((item, idx) => {
    const y = mt + idx * (barH + gap);
    const val = Math.max(0, Math.min(1, item.official_f1));
    const barW = val * innerW;
    const fill = item.is_selected ? "var(--accent)" : item.id === "advanced_hybrid" ? "var(--amber)" : "var(--border-strong)";

    const label = svgEl("text", { x: ml - 8, y: y + barH / 2 + 4, "text-anchor": "end", fill: "var(--ink-primary)", "font-size": 12, "font-weight": item.is_selected ? 700 : 500 });
    label.textContent = item.label;
    svg.appendChild(label);

    const rect = svgEl("rect", { x: ml, y, width: barW, height: barH, rx: 4, fill, opacity: item.is_selected ? "0.95" : "0.85" });
    rect.style.cursor = "pointer";
    rect.addEventListener("pointermove", (e) => {
      const extra = item.ci95_lo !== null ? `95% CI: [${fmtPct(item.ci95_lo)}, ${fmtPct(item.ci95_hi)}]` : item.std !== null ? `± SD: ${(item.std * 100).toFixed(2)} pp` : "Reference split seed";
      showTooltip(e, [item.label, `${item.stage}`, `Official F1: ${fmtPct(val)}`, extra]);
    });
    rect.addEventListener("pointerleave", hideTooltip);
    svg.appendChild(rect);

    if (item.ci95_lo !== null && item.ci95_hi !== null) {
      const x1 = ml + item.ci95_lo * innerW;
      const x2 = ml + item.ci95_hi * innerW;
      const cy = y + barH / 2;
      svg.appendChild(svgEl("line", { x1, y1: cy, x2, y2: cy, stroke: "var(--ink-primary)", "stroke-width": 1.6 }));
      svg.appendChild(svgEl("line", { x1, y1: cy - 4, x2: x1, y2: cy + 4, stroke: "var(--ink-primary)", "stroke-width": 1.6 }));
      svg.appendChild(svgEl("line", { x1: x2, y1: cy - 4, x2, y2: cy + 4, stroke: "var(--ink-primary)", "stroke-width": 1.6 }));
    }

    const vtxt = svgEl("text", { x: ml + barW + 8, y: y + barH / 2 + 4, fill: "var(--ink-primary)", "font-size": 11.5, "font-weight": 700, class: "mono-text" });
    vtxt.textContent = fmtPct(val);
    svg.appendChild(vtxt);
  });

  host.replaceChildren(svg);
}

function renderFoldsTable(folds) {
  const host = document.getElementById("folds-table-host");
  const rows = folds.map((f) =>
    el("tr", {}, [
      el("td", { class: "mono-text", text: `Fold ${f.fold}` }),
      el("td", { class: "num", text: f.training_rows }),
      el("td", { class: "num", text: f.test_rows }),
      el("td", { class: "num", text: fmtPct(f.official_f1) }),
      el("td", { class: "num", text: fmtNum(f.global_threshold, 4) }),
    ]),
  );
  host.replaceChildren(
    el("table", { class: "data-table" }, [
      el("thead", {}, el("tr", {}, [
        el("th", { text: "Outer Fold" }),
        el("th", { class: "num", text: "Train Rows" }),
        el("th", { class: "num", text: "Test Rows" }),
        el("th", { class: "num", text: "Official F1" }),
        el("th", { class: "num", text: "Global Cutoff" }),
      ])),
      el("tbody", {}, rows),
    ]),
  );
}

function renderWordF1Chart(words) {
  const host = document.getElementById("word-f1-chart");
  const w = 560;
  const barH = 22;
  const gap = 8;
  const ml = 88;
  const mr = 64;
  const mt = 10;
  const mb = 26;
  const innerW = w - ml - mr;
  const h = mt + mb + words.length * (barH + gap);

  const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Per-lemma Official F1" });
  [0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const x = ml + tick * innerW;
    svg.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: h - mb, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
    const lbl = svgEl("text", { x, y: h - 7, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 10.5, class: "mono-text" });
    lbl.textContent = `${Math.round(tick * 100)}%`;
    svg.appendChild(lbl);
  });

  words.forEach((item, idx) => {
    const y = mt + idx * (barH + gap);
    const val = Math.max(0, Math.min(1, item.official_f1));
    const fill = val >= 0.8 ? "var(--emerald)" : val >= 0.68 ? "var(--accent)" : "var(--amber)";
    const lbl = svgEl("text", { x: ml - 8, y: y + barH / 2 + 4, "text-anchor": "end", fill: "var(--ink-primary)", "font-size": 12.5, "font-weight": 600 });
    lbl.textContent = item.word;
    svg.appendChild(lbl);

    const rect = svgEl("rect", { x: ml, y, width: val * innerW, height: barH, rx: 4, fill });
    rect.style.cursor = "pointer";
    rect.addEventListener("pointermove", (e) => {
      const g = WORD_GLOSSES[item.word];
      const heading = _langEN && g ? `${item.word} ("${g.en}", ${item.pos})` : `${item.word} (${item.pos})`;
      showTooltip(e, [
        heading,
        `Official F1: ${fmtPct(val)}`,
        `Usages: ${item.usage_count} (${item.positive_count} positive)`,
        `Errors: ${item.fp_count} FP, ${item.fn_count} FN · Click to explore`,
      ]);
    });
    rect.addEventListener("pointerleave", hideTooltip);
    rect.addEventListener("click", () => jumpToWord(item.word));
    svg.appendChild(rect);

    const vtxt = svgEl("text", { x: ml + val * innerW + 8, y: y + barH / 2 + 4, fill: "var(--ink-primary)", "font-size": 11.5, "font-weight": 700, class: "mono-text" });
    vtxt.textContent = fmtPct(val);
    svg.appendChild(vtxt);
  });

  host.replaceChildren(svg);
}

function renderPeriodChart(periods) {
  const host = document.getElementById("period-chart");
  const w = 560;
  const h = 320;
  const ml = 46;
  const mr = 18;
  const mt = 24;
  const mb = 58;
  const innerW = w - ml - mr;
  const innerH = h - mt - mb;
  const maxCount = Math.max(1, ...periods.map((p) => p.usage_count));
  const step = innerW / Math.max(1, periods.length);
  const bw = Math.max(14, step * 0.64);

  const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Corpus usage volume by period" });

  [0, 0.5, 1].forEach((frac) => {
    const val = Math.round(maxCount * frac);
    const y = mt + innerH * (1 - frac);
    svg.appendChild(svgEl("line", { x1: ml, y1: y, x2: w - mr, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
    const lbl = svgEl("text", { x: ml - 6, y: y + 4, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 10.5, class: "mono-text" });
    lbl.textContent = String(val);
    svg.appendChild(lbl);
  });

  periods.forEach((p, idx) => {
    const cx = ml + idx * step + step / 2;
    const x = cx - bw / 2;
    const totalH = (p.usage_count / maxCount) * innerH;
    const posH = (p.gold_positive / maxCount) * innerH;

    const totalBar = svgEl("rect", {
      x,
      y: mt + innerH - totalH,
      width: bw,
      height: totalH,
      rx: 3,
      fill: "var(--border-strong)",
    });
    const posBar = svgEl("rect", {
      x,
      y: mt + innerH - posH,
      width: bw,
      height: posH,
      rx: 3,
      fill: "var(--emerald)",
    });

    [totalBar, posBar].forEach((node) => {
      node.addEventListener("pointermove", (e) => {
        showTooltip(e, [
          `${p.period} · ${p.era}`,
          `Total usages: ${p.usage_count} across ${p.unique_words} words`,
          `Modern target match (gold=1): ${p.gold_positive} (${fmtPct(p.gold_positive_rate, 1)})`,
          `Model predicted match: ${p.pred_positive} (${fmtPct(p.pred_positive_rate, 1)})`,
        ]);
      });
      node.addEventListener("pointerleave", hideTooltip);
    });

    svg.appendChild(totalBar);
    svg.appendChild(posBar);

    const xlabel = svgEl("text", {
      x: cx,
      y: h - mb + 14,
      "text-anchor": "end",
      fill: "var(--ink-muted)",
      "font-size": 10,
      transform: `rotate(-35 ${cx} ${h - mb + 14})`,
      class: "mono-text",
    });
    xlabel.textContent = p.period;
    svg.appendChild(xlabel);
  });

  // Legend
  const leg1 = svgEl("rect", { x: ml, y: 4, width: 10, height: 10, rx: 2, fill: "var(--emerald)" });
  const t1 = svgEl("text", { x: ml + 15, y: 13, fill: "var(--ink-secondary)", "font-size": 11 });
  t1.textContent = "Gold Label = 1 (target sense)";
  const leg2 = svgEl("rect", { x: ml + 195, y: 4, width: 10, height: 10, rx: 2, fill: "var(--border-strong)" });
  const t2 = svgEl("text", { x: ml + 210, y: 13, fill: "var(--ink-secondary)", "font-size": 11 });
  t2.textContent = "Gold Label = 0 (other / historical)";
  svg.appendChild(leg1);
  svg.appendChild(t1);
  svg.appendChild(leg2);
  svg.appendChild(t2);

  host.replaceChildren(svg);
}

function renderWordsSummaryTable(words) {
  const host = document.getElementById("words-summary-table");
  const rows = words.map((item) =>
    el(
      "tr",
      {
        class: "clickable",
        onClick: () => jumpToWord(item.word),
      },
      [
        el("td", {}, [el("strong", { text: item.word }), glossChip(item.word)]),
        el("td", { class: "num", text: fmtPct(item.official_f1) }),
        el("td", { class: "num", text: item.usage_count }),
        el("td", { class: "num", text: fmtPct(item.positive_rate, 1) }),
        el("td", { class: "num", text: fmtPct(item.accuracy, 1) }),
        el("td", { class: "num", text: `${item.fp_count} / ${item.fn_count}` }),
        el("td", { class: "num", text: fmtNum(item.threshold, 4) }),
        el("td", { class: "mono-text", text: `${item.first_period} → ${item.last_period}` }),
      ],
    ),
  );
  host.replaceChildren(
    el("table", { class: "data-table" }, [
      el("thead", {}, el("tr", {}, [
        el("th", { text: "Word" }),
        el("th", { class: "num", text: "Official F1" }),
        el("th", { class: "num", text: "Usages" }),
        el("th", { class: "num", text: "Pos Rate" }),
        el("th", { class: "num", text: "Accuracy" }),
        el("th", { class: "num", text: "FP / FN" }),
        el("th", { class: "num", text: "Cutoff" }),
        el("th", { text: "Period Coverage" }),
      ])),
      el("tbody", {}, rows),
    ]),
  );
}

function populateSelectors(data) {
  const words = data.words.map((w) => w.word).sort();
  const tasksWordSel = document.getElementById("tasks-word-select");
  tasksWordSel.replaceChildren(...words.map((w) => el("option", { value: w, text: formatWordOption(w) })));
  if (!words.includes(state.taskWord)) state.taskWord = words[0];
  tasksWordSel.value = state.taskWord;

  const corpusWordSel = document.getElementById("corpus-word-select");
  corpusWordSel.replaceChildren(
    el("option", { value: "all", text: "All Words (1,983)" }),
    ...words.map((w) => el("option", { value: w, text: formatWordOption(w) })),
  );
  corpusWordSel.value = state.selectedWord;

  const periodSel = document.getElementById("filter-period");
  periodSel.replaceChildren(
    el("option", { value: "all", text: "All Periods" }),
    ...data.periods.map((p) => el("option", { value: p.period, text: `${p.period} (${p.usage_count})` })),
  );

  const inferWordSel = document.getElementById("infer-word");
  inferWordSel.replaceChildren(...words.map((w) => el("option", { value: w, text: formatWordOption(w) })));

  const retWordSel = document.getElementById("ret-word");
  retWordSel.replaceChildren(...words.map((w) => el("option", { value: w, text: formatWordOption(w) })));

  const presetSel = document.getElementById("infer-preset");
  presetSel.replaceChildren(
    ...data.presets.map((p, idx) => el("option", { value: idx, text: p.title })),
  );
  refreshTranslatedControls();
  if (data.presets.length > 0) applyPreset(0);
}

/* ---------- Ablations & Stats Tab ---------- */

async function loadAblations() {
  try {
    const data = await apiFetch("/api/ablations");
    state.ablations = data;
    renderAblationForestChart(data.ablations);
    renderErrorTaxonomy(data.error_taxonomy, data.retrieval_metrics);
    renderAblationsTable(data.ablations);
    renderClassicalComparison(data.classical_subtask2, data.rrf_ablation);
    renderSenseAblations(data.sense_ablations || []);
  } catch (err) {
    showAlert(err.message);
  }
}

function renderAblationForestChart(rows) {
  const host = document.getElementById("ablation-forest-chart");
  const list = rows.filter((r) => r.variant !== "full");
  const w = 640;
  const rowH = 26;
  const gap = 8;
  const ml = 148;
  const mr = 75;
  const mt = 18;
  const mb = 28;
  const innerW = w - ml - mr;
  const h = mt + mb + list.length * (rowH + gap);

  const minD = -0.08;
  const maxD = 0.025;
  const toX = (val) => ml + ((Math.max(minD, Math.min(maxD, val)) - minD) / (maxD - minD)) * innerW;

  const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Ablation F1 delta forest plot" });
  const zeroX = toX(0);
  svg.appendChild(svgEl("line", { x1: zeroX, y1: mt, x2: zeroX, y2: h - mb, stroke: "var(--ink-primary)", "stroke-width": 1.4, "stroke-dasharray": "4 3" }));

  [-0.06, -0.04, -0.02, 0, 0.02].forEach((tick) => {
    const x = toX(tick);
    svg.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: h - mb, stroke: "var(--border)", "stroke-dasharray": "2 3" }));
    const lbl = svgEl("text", { x, y: h - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 10.5, class: "mono-text" });
    lbl.textContent = `${(tick * 100).toFixed(0)} pp`;
    svg.appendChild(lbl);
  });

  list.forEach((r, idx) => {
    const y = mt + idx * (rowH + gap);
    const cy = y + rowH / 2;
    const label = svgEl("text", { x: ml - 8, y: cy + 4, "text-anchor": "end", fill: "var(--ink-primary)", "font-size": 12 });
    label.textContent = r.variant;
    svg.appendChild(label);

    const color = r.delta_vs_full >= 0 ? "var(--emerald)" : "var(--crimson)";
    if (Array.isArray(r.paired_word_ci95) && r.paired_word_ci95.length === 2) {
      const x1 = toX(r.paired_word_ci95[0]);
      const x2 = toX(r.paired_word_ci95[1]);
      svg.appendChild(svgEl("line", { x1, y1: cy, x2, y2: cy, stroke: color, "stroke-width": 2 }));
      svg.appendChild(svgEl("line", { x1, y1: cy - 4, x2: x1, y2: cy + 4, stroke: color, "stroke-width": 1.6 }));
      svg.appendChild(svgEl("line", { x1: x2, y1: cy - 4, x2, y2: cy + 4, stroke: color, "stroke-width": 1.6 }));
    }

    const cx = toX(r.delta_vs_full);
    const dot = svgEl("circle", { cx, cy, r: 5, fill: color });
    dot.style.cursor = "pointer";
    dot.addEventListener("pointermove", (e) => {
      showTooltip(e, [
        r.variant,
        r.hypothesis,
        `Mean F1: ${fmtPct(r.mean_official_f1)} (Δ ${(r.delta_vs_full * 100).toFixed(2)} pp)`,
        `Holm p=${fmtNum(r.holm_p, 4)}`,
      ]);
    });
    dot.addEventListener("pointerleave", hideTooltip);
    svg.appendChild(dot);

    const dtxt = svgEl("text", { x: w - mr + 8, y: cy + 4, fill: "var(--ink-secondary)", "font-size": 11, class: "mono-text" });
    dtxt.textContent = `${r.delta_vs_full >= 0 ? "+" : ""}${(r.delta_vs_full * 100).toFixed(2)}pp`;
    svg.appendChild(dtxt);
  });

  host.replaceChildren(svg);
}

function renderErrorTaxonomy(errorRows, irRows) {
  const host = document.getElementById("error-taxonomy-host");
  const errTable = el("table", { class: "data-table" }, [
    el("thead", {}, el("tr", {}, [
      el("th", { text: "RRF Error Category (Grouped)" }),
      el("th", { class: "num", text: "Mean Count (± SD)" }),
      el("th", { class: "num", text: "Error Share" }),
    ])),
    el("tbody", {}, errorRows.map((r) =>
      el("tr", {}, [
        el("td", { text: r.category }),
        el("td", { class: "num", text: `${fmtNum(r.mean_count, 1)} ± ${fmtNum(r.std_count, 1)}` }),
        el("td", { class: "num", text: fmtPct(r.mean_error_share, 1) }),
      ]),
    )),
  ]);

  const irTable = el("table", { class: "data-table" }, [
    el("thead", {}, el("tr", {}, [
      el("th", { text: "IR System" }),
      el("th", { class: "num", text: "MRR" }),
      el("th", { class: "num", text: "MAP" }),
      el("th", { class: "num", text: "nDCG@10" }),
      el("th", { class: "num", text: "Recall@100" }),
    ])),
    el("tbody", {}, irRows.map((r) =>
      el("tr", {}, [
        el("td", { class: "mono-text", text: r.system }),
        el("td", { class: "num", text: fmtNum(r.mrr, 3) }),
        el("td", { class: "num", text: fmtNum(r.map, 3) }),
        el("td", { class: "num", text: fmtNum(r.ndcg10, 3) }),
        el("td", { class: "num", text: fmtPct(r.recall100, 1) }),
      ]),
    )),
  ]);

  host.replaceChildren(
    el("div", { class: "table-scroll" }, errTable),
    el("div", { class: "table-scroll" }, irTable),
  );
}

function renderAblationsTable(rows) {
  const host = document.getElementById("ablations-table-host");
  host.replaceChildren(
    el("table", { class: "data-table" }, [
      el("thead", {}, el("tr", {}, [
        el("th", { text: "Variant" }),
        el("th", { class: "num", text: "3-Seed F1" }),
        el("th", { class: "num", text: "SD" }),
        el("th", { class: "num", text: "Delta vs Full" }),
        el("th", { class: "num", text: "Pooled Macro" }),
        el("th", { class: "num", text: "Exact p" }),
        el("th", { class: "num", text: "Holm p" }),
        el("th", { text: "Hypothesis Tested" }),
      ])),
      el("tbody", {}, rows.map((r) =>
        el("tr", { class: r.variant === "full" ? "row-selected" : "" }, [
          el("td", { class: "mono-text", text: r.variant }),
          el("td", { class: "num", text: fmtPct(r.mean_official_f1) }),
          el("td", { class: "num", text: (r.std_over_split_seeds * 100).toFixed(2) + " pp" }),
          el("td", { class: "num", text: r.delta_vs_full === 0 ? "Ref" : `${(r.delta_vs_full * 100).toFixed(2)} pp` }),
          el("td", { class: "num", text: fmtPct(r.mean_pooled_macro_f1) }),
          el("td", { class: "num", text: r.exact_word_p === null ? "—" : fmtNum(r.exact_word_p, 4) }),
          el("td", { class: "num", text: r.holm_p === null ? "—" : fmtNum(r.holm_p, 4) }),
          el("td", { text: r.hypothesis }),
        ]),
      )),
    ]),
  );
}

function renderClassicalComparison(classical, rrfRows) {
  const host = document.getElementById("retrieval-comparison-host");
  host.replaceChildren(
    el("table", { class: "data-table" }, [
      el("thead", {}, el("tr", {}, [
        el("th", { text: "Assignment 1 Baseline" }),
        el("th", { text: "Representation" }),
        el("th", { class: "num", text: "Pooled Macro-F1 (80/20)" }),
        el("th", { class: "num", text: "Balanced Acc" }),
        el("th", { class: "num", text: "Accuracy" }),
      ])),
      el("tbody", {}, classical.map((r) =>
        el("tr", {}, [
          el("td", { class: "mono-text", text: r.model }),
          el("td", { text: r.representation }),
          el("td", { class: "num", text: fmtPct(r.macro_f1) }),
          el("td", { class: "num", text: fmtPct(r.balanced_accuracy) }),
          el("td", { class: "num", text: fmtPct(r.accuracy) }),
        ]),
      )),
    ]),
    el("div", { style: "margin-top:16px" }, el("table", { class: "data-table" }, [
      el("thead", {}, el("tr", {}, [
        el("th", { text: "RRF Smoothing Axis" }),
        el("th", { class: "num", text: "MRR" }),
        el("th", { class: "num", text: "MAP" }),
        el("th", { class: "num", text: "nDCG@10" }),
      ])),
      el("tbody", {}, rrfRows.map((r) =>
        el("tr", {}, [
          el("td", { class: "mono-text", text: r.variant }),
          el("td", { class: "num", text: fmtNum(r.mrr, 4) }),
          el("td", { class: "num", text: fmtNum(r.map, 4) }),
          el("td", { class: "num", text: fmtNum(r.ndcg10, 4) }),
        ]),
      )),
    ])),
  );
}

/* ---------- Corpus Explorer Tab ---------- */

function jumpToWord(word) {
  state.selectedWord = word;
  state.usagesPage.word = word;
  state.usagesPage.offset = 0;
  document.getElementById("corpus-word-select").value = word;
  switchTab("corpus");
  ensureWordLoaded(word);
  loadUsages();
}

async function ensureWordLoaded(word) {
  if (!word || word === "all") return;
  try {
    let detail = state.wordCache.get(word);
    if (!detail) {
      detail = await apiFetch(`/api/word?name=${encodeURIComponent(word)}`);
      state.wordCache.set(word, detail);
    }
    renderWordSpotlight(detail);
  } catch (err) {
    showAlert(err.message);
  }
}

function renderWordSpotlight(d) {
  const spotWord = document.getElementById("spotlight-word");
  spotWord.replaceChildren(
    document.createTextNode(d.word),
    glossChip(d.word),
  );
  document.getElementById("spotlight-definition").textContent = d.definition;
  refreshEnWordPanel();

  const c = d.confusion;
  document.getElementById("spotlight-metrics").replaceChildren(
    el("div", { class: "mini-kpi" }, [el("span", { text: "Official F1" }), el("strong", { text: fmtPct(d.official_f1) })]),
    el("div", { class: "mini-kpi" }, [el("span", { text: "Cutoff" }), el("strong", { text: fmtNum(d.threshold, 4) })]),
    el("div", { class: "mini-kpi" }, [el("span", { text: "TP / TN" }), el("strong", { text: `${c.tp} / ${c.tn}` })]),
    el("div", { class: "mini-kpi" }, [el("span", { text: "FP / FN" }), el("strong", { text: `${c.fp} / ${c.fn}` })]),
  );

  // Timeline SVG
  const host = document.getElementById("word-timeline-chart");
  const w = 540;
  const h = 220;
  const ml = 42;
  const mr = 16;
  const mt = 20;
  const mb = 52;
  const innerW = w - ml - mr;
  const innerH = h - mt - mb;
  const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": `${d.word} positive rate by period` });

  [0, 0.5, 1].forEach((tick) => {
    const y = mt + innerH * (1 - tick);
    svg.appendChild(svgEl("line", { x1: ml, y1: y, x2: w - mr, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
    const lbl = svgEl("text", { x: ml - 6, y: y + 4, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 10, class: "mono-text" });
    lbl.textContent = `${Math.round(tick * 100)}%`;
    svg.appendChild(lbl);
  });

  const step = innerW / Math.max(1, d.timeline.length);
  const goldPts = [];
  const predPts = [];

  d.timeline.forEach((pt, idx) => {
    const cx = ml + idx * step + step / 2;
    if (pt.gold_positive_rate !== null) goldPts.push(`${cx},${mt + innerH * (1 - pt.gold_positive_rate)}`);
    if (pt.pred_positive_rate !== null) predPts.push(`${cx},${mt + innerH * (1 - pt.pred_positive_rate)}`);
    const xl = svgEl("text", { x: cx, y: h - mb + 14, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 9.5, transform: `rotate(-35 ${cx} ${h - mb + 14})`, class: "mono-text" });
    xl.textContent = pt.period;
    svg.appendChild(xl);
  });

  if (goldPts.length > 1) {
    svg.appendChild(svgEl("polyline", { points: goldPts.join(" "), fill: "none", stroke: "var(--emerald)", "stroke-width": 2.4 }));
  }
  if (predPts.length > 1) {
    svg.appendChild(svgEl("polyline", { points: predPts.join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2.2, "stroke-dasharray": "5 3" }));
  }

  d.timeline.forEach((pt, idx) => {
    if (pt.count === 0) return;
    const cx = ml + idx * step + step / 2;
    const gy = mt + innerH * (1 - pt.gold_positive_rate);
    const py = mt + innerH * (1 - pt.pred_positive_rate);
    const dotG = svgEl("circle", { cx, cy: gy, r: 4.5, fill: "var(--emerald)" });
    const dotP = svgEl("circle", { cx, cy: py, r: 4, fill: "var(--accent)" });
    [dotG, dotP].forEach((dot) => {
      dot.addEventListener("pointermove", (e) => {
        showTooltip(e, [
          `${d.word} @ ${pt.period}`,
          `Usages: ${pt.count}`,
          `Gold target share: ${fmtPct(pt.gold_positive_rate, 1)}`,
          `Predicted target share: ${fmtPct(pt.pred_positive_rate, 1)}`,
          `Fold OOF accuracy: ${fmtPct(pt.accuracy, 1)}`,
        ]);
      });
      dot.addEventListener("pointerleave", hideTooltip);
    });
    svg.appendChild(dotG);
    svg.appendChild(dotP);
  });

  svg.appendChild(svgEl("rect", { x: ml, y: 2, width: 10, height: 10, rx: 2, fill: "var(--emerald)" }));
  const lg1 = svgEl("text", { x: ml + 14, y: 11, fill: "var(--ink-secondary)", "font-size": 10.5 });
  lg1.textContent = "Gold Share";
  svg.appendChild(lg1);
  svg.appendChild(svgEl("rect", { x: ml + 102, y: 2, width: 10, height: 10, rx: 2, fill: "var(--accent)" }));
  const lg2 = svgEl("text", { x: ml + 116, y: 11, fill: "var(--ink-secondary)", "font-size": 10.5 });
  lg2.textContent = "Predicted Share (XLM-R)";
  svg.appendChild(lg2);
  host.replaceChildren(svg);

  // Senses box
  const renderSenseMap = (title, mapObj) => {
    const entries = Object.entries(mapObj);
    return el("div", { class: "sense-box" }, [
      el("h5", { text: title }),
      entries.length
        ? el("div", {}, entries.map(([sid, cnt]) => el("div", { class: "mono-text", text: `Sense ${sid}: ${cnt} usages` })))
        : el("div", { class: "hint-text", text: "No usages recorded in this era." }),
    ]);
  };
  document.getElementById("word-senses-host").replaceChildren(
    renderSenseMap("Historical (1880–1915)", d.era_senses.historical),
    renderSenseMap("Modern (2006–2023)", d.era_senses.modern),
  );
}

async function loadUsages() {
  const f = state.usagesPage;
  const qs = new URLSearchParams({
    word: f.word,
    period: f.period,
    outcome: f.outcome,
    fold: f.fold,
    q: f.query,
    offset: String(f.offset),
    limit: String(f.limit),
  });
  try {
    const res = await apiFetch(`/api/usages?${qs.toString()}`);
    f.total = res.total;
    const s = res.summary;
    document.getElementById("corpus-filter-stats").replaceChildren(
      el("span", { class: "badge", text: `${res.total} matches` }),
      el("span", { class: "badge badge-ok", text: `TP ${s.tp} · TN ${s.tn}` }),
      el("span", { class: "badge badge-err", text: `FP ${s.fp} · FN ${s.fn}` }),
    );

    const list = document.getElementById("concordance-list");
    if (!res.items.length) {
      list.replaceChildren(el("div", { class: "empty-state", text: "No corpus usages match the active filters." }));
    } else {
      list.replaceChildren(
        ...res.items.map((item) => {
          const outcomeLabel = { tp: "TP (Match)", tn: "TN (Non-match)", fp: "FP (False Pos)", fn: "FN (Missed)" }[item.outcome] || item.outcome;
          const badgeCls = item.outcome === "tp" ? "badge-ok" : item.outcome === "tn" ? "badge" : "badge-err";
          const txtNode = el("div", { class: "usage-text" });
          txtNode.appendChild(buildKwicFragment(item.text, item.start, item.end));

          return el("div", { class: `usage-card outcome-${item.outcome}` }, [
            el("div", { class: "usage-head" }, [
              el("div", { class: "usage-meta" }, [
                el("strong", { text: item.word }),
                glossChip(item.word),
                el("span", { class: "mono-text", text: item.sentence_id }),
                el("span", { class: "badge", text: `${item.period_label} (${item.year || "—"})` }),
                el("span", { class: "badge", text: `Fold ${item.outer_fold} · Group ${item.near_dup}` }),
                el("span", { class: "badge badge-accent", text: Number.isInteger(item.predicted_cluster) ? `1a cluster C${item.predicted_cluster}` : "1a cluster unavailable" }),
              ]),
              el("div", { class: "usage-meta" }, [
                el("span", { class: "mono-text", text: `score=${fmtNum(item.score, 3)} / th=${fmtNum(item.threshold, 3)}` }),
                el("span", { class: `badge ${badgeCls}`, text: outcomeLabel }),
                el("button", {
                  class: "btn btn-ghost btn-sm",
                  type: "button",
                  text: "Test in Studio",
                  onClick: () => {
                    loadUsageIntoStudio(item);
                    switchTab("inference");
                  },
                }),
              ]),
            ]),
            txtNode,
            buildEnGlossBar(item.word, item.gold),
          ]);
        }),
      );
    }

    const startIdx = res.total === 0 ? 0 : f.offset + 1;
    const endIdx = Math.min(res.total, f.offset + res.items.length);
    document.getElementById("page-info").textContent = `Showing ${startIdx}–${endIdx} of ${res.total}`;
    document.getElementById("page-prev").disabled = f.offset <= 0;
    document.getElementById("page-next").disabled = f.offset + f.limit >= res.total;
  } catch (err) {
    showAlert(err.message);
  }
}

/* ---------- Live XLM-R Inference Studio ---------- */

function tokenizeWithOffsets(text) {
  const tokens = [];
  const regex = /[\p{L}\p{N}_-]+/gu;
  let match;
  while ((match = regex.exec(text)) !== null) {
    tokens.push({ token: match[0], start: match.index, end: match.index + match[0].length });
  }
  return tokens;
}

function loadUsageIntoStudio(item) {
  document.getElementById("infer-word").value = item.word;
  document.getElementById("infer-text").value = item.text;
  document.getElementById("infer-start").value = String(item.start);
  document.getElementById("infer-end").value = String(item.end);
  refreshInferenceStudioUI();
}

function applyPreset(index) {
  const preset = state.overview?.presets?.[index];
  if (preset) loadUsageIntoStudio(preset);
}

function autoDetectTargetSpan() {
  const word = document.getElementById("infer-word").value.trim().toLowerCase();
  const text = document.getElementById("infer-text").value;
  if (!text) return;
  const stem = word.endsWith("a") && word.length > 2 ? word.slice(0, -1) : word;
  const tokens = tokenizeWithOffsets(text);
  const found =
    tokens.find((t) => t.token.toLowerCase() === word) ||
    tokens.find((t) => t.token.toLowerCase().startsWith(stem)) ||
    tokens[0];
  if (found) {
    document.getElementById("infer-start").value = String(found.start);
    document.getElementById("infer-end").value = String(found.end);
  }
  refreshInferenceStudioUI();
}

function refreshInferenceStudioUI() {
  const word = document.getElementById("infer-word").value;
  const text = document.getElementById("infer-text").value;
  let start = parseInt(document.getElementById("infer-start").value, 10);
  let end = parseInt(document.getElementById("infer-end").value, 10);
  if (Number.isNaN(start)) start = 0;
  if (Number.isNaN(end)) end = 0;

  const wInfo = state.overview?.words?.find((w) => w.word === word);
  const gInfo = WORD_GLOSSES[word];
  const defHost = document.getElementById("infer-word-def");
  if (wInfo) {
    defHost.replaceChildren(
      document.createTextNode(`${wInfo.word}: ${wInfo.definition} (trained cutoff ${fmtNum(wInfo.threshold, 4)})`),
      _langEN && gInfo
        ? el("div", { class: "hint-text", style: "margin-top:4px", text: `EN ("${gInfo.en}"): ${gInfo.defEn}` })
        : null,
    );
  } else {
    defHost.textContent = "";
  }

  const preview = document.getElementById("infer-preview");
  preview.replaceChildren();
  if (text && start >= 0 && end > start && end <= text.length) {
    preview.appendChild(buildKwicFragment(text, start, end));
    document.getElementById("infer-span-badge").textContent = `Selected [${start}:${end}]: "${text.slice(start, end)}"`;
  } else {
    preview.textContent = text || "Enter Swedish context text above.";
    document.getElementById("infer-span-badge").textContent = "Selected: Invalid or empty span";
  }

  const picker = document.getElementById("token-picker");
  const tokens = tokenizeWithOffsets(text).slice(0, 120);
  picker.replaceChildren(
    ...tokens.map((tok) => {
      const isSelected = tok.start === start && tok.end === end;
      return el("button", {
        type: "button",
        class: `token-chip${isSelected ? " selected" : ""}`,
        text: tok.token,
        title: `Offsets [${tok.start}, ${tok.end}]`,
        onClick: () => {
          document.getElementById("infer-start").value = String(tok.start);
          document.getElementById("infer-end").value = String(tok.end);
          refreshInferenceStudioUI();
        },
      });
    }),
  );
}

async function runLivePrediction() {
  const btn = document.getElementById("run-predict-btn");
  const host = document.getElementById("predict-result-host");
  const payload = {
    word: document.getElementById("infer-word").value,
    text: document.getElementById("infer-text").value,
    start: Number(document.getElementById("infer-start").value),
    end: Number(document.getElementById("infer-end").value),
  };

  btn.disabled = true;
  btn.textContent = "Scoring with XLM-R…";
  showAlert("");

  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const pctScore = Math.max(0, Math.min(100, res.score * 100));
    const pctThresh = Math.max(0, Math.min(100, res.word_threshold * 100));

    host.replaceChildren(
      el("div", { class: `verdict-box ${res.prediction === 1 ? "pos" : "neg"}` }, [
        el("span", { class: `badge ${res.prediction === 1 ? "badge-ok" : "badge-warn"}`, text: `Prediction: Label ${res.prediction}` }),
        el("div", { class: "verdict-title", text: res.prediction_label }),
        el("div", { class: "hint-text", text: `Target surface: "${res.target_surface}" [${res.start}:${res.end}] · ${res.target_subwords} subword token(s) across ${res.context_tokens} context tokens` }),
      ]),
      el("div", {}, [
        el("div", { class: "field-label-row" }, [
          el("span", { class: "small-label", text: "SVM Calibrated Score vs. Word Threshold" }),
          el("span", { class: "mono-pill", text: `score ${fmtNum(res.score, 4)} vs threshold ${fmtNum(res.word_threshold, 4)}` }),
        ]),
        el("div", { class: "gauge-track", role: "img", "aria-label": `Score ${fmtNum(res.score, 3)} versus threshold ${fmtNum(res.word_threshold, 3)}` }, [
          el("div", { class: "gauge-fill", style: `width:${pctScore}%` }),
          el("div", { class: "gauge-marker", style: `left:${pctThresh}%`, title: `Threshold ${fmtNum(res.word_threshold, 4)}` }),
        ]),
        el("div", { class: "field-label-row hint-text" }, [
          el("span", { text: "0.0 (Historical / Non-target)" }),
          el("span", { text: `Margin: ${res.margin_from_threshold >= 0 ? "+" : ""}${fmtNum(res.margin_from_threshold, 4)}` }),
          el("span", { text: "1.0 (Modern target definition)" }),
        ]),
      ]),
      el("div", { class: "mini-kpi-row" }, [
        el("div", { class: "mini-kpi" }, [el("span", { text: "Latency" }), el("strong", { text: `${res.latency_ms} ms` })]),
        el("div", { class: "mini-kpi" }, [el("span", { text: "Global Cutoff" }), el("strong", { text: fmtNum(res.global_threshold, 3) })]),
        el("div", { class: "mini-kpi" }, [
          el("span", { text: "Train Overlap" }),
          el("strong", { text: res.training_context_overlap ? "Yes (Dev Row)" : "Unseen Context" }),
        ]),
      ]),
      el("div", {}, [
        el("span", { class: "small-label", text: "160-Char Context Window Fed to Frozen XLM-R:" }),
        el("div", { class: "kwic-preview", text: res.context_window }),
      ]),
    );
  } catch (err) {
    host.replaceChildren(el("div", { class: "alert-banner", text: err.message }));
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Live XLM-R Classification";
  }
}

/* ---------- IR Retrieval Explorer ---------- */

async function runRetrieval(event) {
  event.preventDefault();
  const btn = document.getElementById("run-ret-btn");
  const host = document.getElementById("retrieval-results-host");
  btn.disabled = true;
  btn.textContent = "Querying…";

  try {
    const res = await apiFetch("/api/retrieval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        word: document.getElementById("ret-word").value,
        system: document.getElementById("ret-system").value,
        mode: document.getElementById("ret-mode").value,
        definition: document.getElementById("ret-def").value,
        top_k: Number(document.getElementById("ret-topk").value),
      }),
    });
    const header = el("div", { class: "definition-quote" }, [
      el("div", {}, [
        el("strong", { text: `${res.system.toUpperCase()} (${res.mode}) · Word "${res.word}" · Rank Cutoff K <= ${res.cutoff}` }),
        glossChip(res.word),
      ]),
      el("div", { class: "hint-text", style: "margin-top:4px", text: `Query: ${res.definition}` }),
      buildEnGlossBar(res.word),
    ]);
    const hits = res.hits.map((hit) =>
      el("div", { class: `usage-card ${hit.label_value === 1 ? "outcome-tp" : ""}` }, [
        el("div", { class: "usage-head" }, [
          el("div", { class: "usage-meta" }, [
            el("span", { class: "badge badge-accent", text: `Rank #${hit.rank}` }),
            el("span", { class: "mono-text", text: hit.sentence_id }),
            el("span", { class: "mono-text", text: `score=${fmtNum(hit.score, 4)}` }),
          ]),
          el("div", { class: "usage-meta" }, [
            el("span", { class: `badge ${hit.prediction === 1 ? "badge-ok" : "badge"}`, text: `Pred ${hit.prediction} (rank<=K)` }),
            el("span", { class: `badge ${hit.label_value === 1 ? "badge-ok" : "badge-warn"}`, text: `Dev Gold ${hit.label_value}` }),
          ]),
        ]),
        el("div", { class: "usage-text", text: hit.text }),
        buildEnGlossBar(res.word, hit.label_value),
      ]),
    );
    host.replaceChildren(header, ...hits);
  } catch (err) {
    host.replaceChildren(el("div", { class: "alert-banner", text: err.message }));
  } finally {
    btn.disabled = false;
    btn.textContent = "Query Rankings";
  }
}

/* ---------- Bootstrap & Event Wiring ---------- */

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  const mobileBtn = document.getElementById("mobile-nav-btn");
  mobileBtn.addEventListener("click", () => {
    const rail = document.getElementById("nav-rail");
    const open = rail.classList.toggle("open");
    mobileBtn.setAttribute("aria-expanded", open ? "true" : "false");
  });

  document.getElementById("corpus-word-select").addEventListener("change", (e) => {
    const val = e.target.value;
    state.usagesPage.word = val;
    state.usagesPage.offset = 0;
    if (val !== "all") {
      state.selectedWord = val;
      ensureWordLoaded(val);
    }
    loadUsages();
  });

  document.getElementById("filter-period").addEventListener("change", (e) => {
    state.usagesPage.period = e.target.value;
    state.usagesPage.offset = 0;
    loadUsages();
  });

  document.getElementById("filter-outcome").addEventListener("change", (e) => {
    state.usagesPage.outcome = e.target.value;
    state.usagesPage.offset = 0;
    loadUsages();
  });

  document.getElementById("filter-fold").addEventListener("change", (e) => {
    state.usagesPage.fold = e.target.value;
    state.usagesPage.offset = 0;
    loadUsages();
  });

  let searchTimer = null;
  document.getElementById("filter-query").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.usagesPage.query = e.target.value;
      state.usagesPage.offset = 0;
      loadUsages();
    }, 180);
  });

  document.getElementById("page-prev").addEventListener("click", () => {
    state.usagesPage.offset = Math.max(0, state.usagesPage.offset - state.usagesPage.limit);
    loadUsages();
  });

  document.getElementById("page-next").addEventListener("click", () => {
    if (state.usagesPage.offset + state.usagesPage.limit < state.usagesPage.total) {
      state.usagesPage.offset += state.usagesPage.limit;
      loadUsages();
    }
  });

  // Live Studio listeners
  document.getElementById("infer-preset").addEventListener("change", (e) => applyPreset(Number(e.target.value)));
  document.getElementById("infer-word").addEventListener("change", autoDetectTargetSpan);
  document.getElementById("infer-text").addEventListener("input", refreshInferenceStudioUI);
  document.getElementById("infer-start").addEventListener("input", refreshInferenceStudioUI);
  document.getElementById("infer-end").addEventListener("input", refreshInferenceStudioUI);
  document.getElementById("infer-auto-btn").addEventListener("click", autoDetectTargetSpan);
  document.getElementById("run-predict-btn").addEventListener("click", runLivePrediction);
  document.getElementById("tasks-word-select").addEventListener("change", (e) => {
    state.taskWord = e.target.value;
    loadTaskWord(state.taskWord);
  });
  document.getElementById("tasks-open-corpus").addEventListener("click", () => jumpToWord(state.taskWord));

  // Retrieval form
  document.getElementById("retrieval-form").addEventListener("submit", runRetrieval);

  // Keyboard "/" focuses Corpus search when in Corpus tab
  window.addEventListener("keydown", (e) => {
    if (e.key === "/" && state.activeTab === "corpus" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
      e.preventDefault();
      document.getElementById("filter-query").focus();
    }
  });

  window.addEventListener("hashchange", () => {
    switchTab(window.location.hash.replace("#", ""), false);
  });
}

async function init() {
  initTheme();
  initLang();
  bindEvents();
  try {
    const [health, overview] = await Promise.all([apiFetch("/api/health"), apiFetch("/api/overview")]);
    const pill = document.getElementById("health-pill");
    if (health.offline_encoder_ready && health.checkpoint_ready) {
      pill.textContent = `Offline XLM-R Ready · ${health.rows} Usages`;
      pill.classList.remove("warn");
    } else {
      pill.textContent = `Data Ready (${health.rows} rows) · Check Weights`;
      pill.classList.add("warn");
    }
    renderOverview(overview);
    state.selectedWord = overview.words[0]?.word || "motiv";
    state.usagesPage.word = state.selectedWord;
    document.getElementById("corpus-word-select").value = state.selectedWord;
    loadUsages();
    const initialTab = window.location.hash.replace("#", "") || "overview";
    switchTab(initialTab, false);
  } catch (err) {
    showAlert(`Failed to load workbench data: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
