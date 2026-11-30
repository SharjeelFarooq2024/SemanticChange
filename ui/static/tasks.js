/* Original XLM-R task 1a/1b views. Data and chart labels use safe DOM APIs. */
"use strict";

function renderTaskCards(summary) {
  const host = document.getElementById("three-task-kpis");
  const note = document.getElementById("three-task-scope");
  if (!summary?.available) {
    host.replaceChildren(el("div", { class: "empty-state", text: summary?.message || "Three-task results are unavailable." }));
    note.textContent = "Saved results are required; missing metrics are never inferred from the binary score.";
    return;
  }
  host.replaceChildren(...summary.tasks.map((task) => el("article", { class: "kpi-card task-card" }, [
    el("div", { class: "task-card-heading" }, [el("span", { class: "task-id", text: task.id }), el("span", { class: "kpi-label", text: task.title })]),
    el("div", { class: "kpi-value", text: task.format === "correlation" ? fmtNum(task.value, 4) : fmtPct(task.value) }),
    el("div", { class: "task-metric-name", text: task.metric }),
    el("div", { class: "kpi-sub", text: task.scope }),
    el("button", { type: "button", class: "btn btn-ghost btn-sm task-link", text: task.id === "2" ? "Open binary studio →" : "Explore senses & change →", onClick: () => switchTab(task.id === "2" ? "inference" : "tasks") }),
  ])));
  note.textContent = `${summary.rows.toLocaleString()} usages · ${summary.words} Swedish words. ${summary.scope} The original binary checkpoint is unchanged.`;
}

async function loadTaskWord(word) {
  if (!word) return;
  try {
    let data = state.taskCache.get(word);
    if (!data) {
      data = await apiFetch(`/api/tasks?word=${encodeURIComponent(word)}`);
      state.taskCache.set(word, data);
    }
    if (state.taskWord !== word) return;
    if (!data.available) {
      document.getElementById("task-word-kpis").replaceChildren(el("div", { class: "empty-state", text: data.message }));
      ["sense-distribution-chart", "cluster-legend", "temporal-change-chart", "temporal-change-table"].forEach((id) => document.getElementById(id).replaceChildren());
      return;
    }
    const stats = [
      ["1a · Word B-cubed F1", fmtPct(data.bcubed_f1), `Precision ${fmtPct(data.bcubed_precision)} · Recall ${fmtPct(data.bcubed_recall)}`],
      ["Discovered senses", String(data.clusters ?? "—"), `${data.usage_count} usages · anonymous cluster IDs`],
      ["1b · Eligible transitions", String(data.changes.filter((row) => row.eligible).length), `${data.periods.length} observed periods · minimum 10 usages each`],
    ];
    document.getElementById("task-word-kpis").replaceChildren(...stats.map(([label, value, sub]) => el("div", { class: "kpi-card" }, [
      el("div", { class: "kpi-label", text: label }), el("div", { class: "kpi-value", text: value }), el("div", { class: "kpi-sub", text: sub }),
    ])));
    renderSenseDistribution(data);
    renderTemporalChange(data);
  } catch (error) {
    showAlert(`Sense/change results: ${error.message}`);
  }
}

function clusterColor(cluster) { return `hsl(${(Number(cluster) * 137.508 + 190) % 360} 55% 48%)`; }

function taskChart(label, periods) {
  const width = 820, height = 290, left = 45, right = 15, top = 20, bottom = 66;
  const innerWidth = width - left - right, innerHeight = height - top - bottom;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  for (const value of [0, 0.25, 0.5, 0.75, 1]) {
    const y = top + innerHeight * (1-value);
    svg.appendChild(svgEl("line", { x1: left, x2: width-right, y1: y, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 4" }));
    const text = svgEl("text", { x: left-9, y: y+4, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 11 });
    text.textContent = value.toFixed(2);
    svg.appendChild(text);
  }
  const step = innerWidth/Math.max(periods.length, 1);
  periods.forEach((period, i) => {
    const x = left + step*(i+0.5), y = height-bottom+18;
    const text = svgEl("text", { x, y, transform: `rotate(-28 ${x} ${y})`, "text-anchor": "end", fill: "var(--ink-secondary)", "font-size": 10.5 });
    text.textContent = period;
    svg.appendChild(text);
  });
  return { svg, left, top, innerHeight, step };
}

function renderSenseDistribution(data) {
  const chart = taskChart(`${data.word}: predicted sense proportions by period`, data.periods);
  const { svg, left, top, innerHeight, step } = chart;
  data.periods.forEach((period, i) => {
    const rows = data.distributions.filter((row) => row.period === period).sort((a,b) => a.cluster-b.cluster);
    let accumulated = 0;
    rows.forEach((row) => {
      const segment = svgEl("rect", { x: left+step*(i+0.16), y: top+innerHeight*(1-accumulated-row.proportion),
        width: step*0.68, height: Math.max(0, innerHeight*row.proportion), fill: clusterColor(row.cluster) });
      segment.addEventListener("pointermove", (event) => showTooltip(event, [`${data.word} · ${period}`, `Predicted cluster C${row.cluster}`, `${row.count} usages · ${fmtPct(row.proportion, 1)}`]));
      segment.addEventListener("pointerleave", hideTooltip);
      svg.appendChild(segment);
      accumulated += row.proportion;
    });
  });
  document.getElementById("sense-distribution-chart").replaceChildren(svg);
  const clusters = [...new Set(data.distributions.map((row) => row.cluster))].sort((a,b) => a-b);
  document.getElementById("cluster-legend").replaceChildren(...clusters.map((cluster) => el("span", { class: "cluster-key" }, [
    el("span", { class: "legend-swatch", style: `background:${clusterColor(cluster)}` }), `C${cluster}`,
  ])));
}

function renderTemporalChange(data) {
  const host = document.getElementById("temporal-change-chart");
  if (!data.changes.length) {
    host.replaceChildren(el("div", { class: "empty-state", text: "At least two observed periods are required for temporal change." }));
    document.getElementById("temporal-change-table").replaceChildren();
    return;
  }
  const labels = data.changes.map((row) => `${row.period_1.slice(0,4)} → ${row.period_2.slice(0,4)}`);
  const { svg, left, top, innerHeight, step } = taskChart(`${data.word}: predicted versus annotated adjacent-period change`, labels);
  data.changes.forEach((row,i) => {
    [[row.gold_distance, "var(--emerald)", -0.2, "Annotated"], [row.predicted_distance, "var(--accent)", 0.03, "Predicted"]].forEach(([value, color, offset, name]) => {
      if (value === null) return;
      const bar = svgEl("rect", { x: left+step*(i+0.5+offset), y: top+innerHeight*(1-value),
        width: step*0.2, height: innerHeight*value, fill: color, opacity: row.eligible ? 1 : 0.4, rx: 2 });
      bar.addEventListener("pointermove", (event) => showTooltip(event, [`${row.period_1} → ${row.period_2}`, `${name} JS distance: ${fmtNum(value, 4)}`, `${row.count_1} / ${row.count_2} usages`, row.eligible ? "Included in official temporal scoring" : "Excluded: a period has fewer than 10 usages"]));
      bar.addEventListener("pointerleave", hideTooltip);
      svg.appendChild(bar);
    });
  });
  host.replaceChildren(el("div", { class: "cluster-legend" }, [
    el("span", { class: "cluster-key" }, [el("span", { class: "legend-swatch gold-swatch" }), "Annotated"]),
    el("span", { class: "cluster-key" }, [el("span", { class: "legend-swatch predicted-swatch" }), "Predicted"]),
  ]), svg);
  document.getElementById("temporal-change-table").replaceChildren(el("table", { class: "data-table" }, [
    el("thead", {}, el("tr", {}, ["Period pair", "Usages", "Annotated JS", "Predicted JS", "Official score"].map((text) => el("th", { text })))),
    el("tbody", {}, data.changes.map((row) => el("tr", {}, [
      el("td", { class: "mono-text", text: `${row.period_1} → ${row.period_2}` }),
      el("td", { class: "num", text: `${row.count_1} / ${row.count_2}` }),
      el("td", { class: "num", text: fmtNum(row.gold_distance) }),
      el("td", { class: "num", text: fmtNum(row.predicted_distance) }),
      el("td", { text: row.eligible ? "Included" : "Excluded (<10)" }),
    ]))),
  ]));
}

function renderSenseAblations(rows) {
  const host = document.getElementById("sense-ablations-table");
  const note = document.getElementById("sense-ablations-note");
  if (!rows.length) {
    host.replaceChildren(el("div", { class: "empty-state", text: "Sense/change ablations are unavailable; no values are substituted." }));
    note.textContent = "Run the saved sense/change control experiment to populate this table.";
    return;
  }
  const delta = (value, scale=1) => value === null ? "—" : `${value >= 0 ? "+" : ""}${(value*scale).toFixed(scale === 100 ? 2 : 4)}`;
  host.replaceChildren(el("table", { class: "data-table" }, [
    el("thead", {}, el("tr", {}, ["Variant", "1a B-cubed F1", "Δ F1 (points)", "1b Spearman", "Δ correlation", "Clusters", "Control"].map((text) => el("th", { text })))),
    el("tbody", {}, rows.map((row) => el("tr", { class: row.variant === "full" ? "reference-row" : "" }, [
      el("td", { class: "mono-text", text: row.variant === "full" ? "full (reference)" : row.variant }),
      el("td", { class: "num", text: fmtPct(row.bcubed_f1) }), el("td", { class: "num", text: delta(row.bcubed_delta, 100) }),
      el("td", { class: "num", text: fmtNum(row.spearman) }), el("td", { class: "num", text: delta(row.spearman_delta) }),
      el("td", { class: "num", text: row.predicted_clusters_total }), el("td", { text: row.hypothesis }),
    ]))),
  ]));
  const collapsed = rows.find((row) => row.variant === "one_cluster");
  note.textContent = `Deterministic development controls; no seed SD or significance claim. ${collapsed ? `The one-cluster control scores ${fmtPct(collapsed.bcubed_f1)} B-cubed F1 but has zero temporal correlation. ` : ""}Some controls improve 1a while weakening 1b; the frozen reference is not the best variant for every metric. Subtask 2 results are unchanged by these controls.`;
}
