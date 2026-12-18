(function () {
  "use strict";
  const D = window.FPSW;
  const COMS = Object.keys(D.meta.commodities);
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const el = (name, attrs, parent, text) => {
    const n = document.createElementNS(NS, name);
    for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  };
  const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
  const sgn = (x, d = 2) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
  const monthName = (ym) => new Date(ym + "-01T00:00:00Z").toLocaleString("en", { month: "short", year: "numeric", timeZone: "UTC" });
  const addMonths = (ym, n) => { const [y, m] = ym.split("-").map(Number); const d = new Date(Date.UTC(y, m - 1 + n, 1)); return d.toISOString().slice(0, 7); };

  let current = COMS[0];

  // ---------------------------------------------------------------- header
  $("asof").textContent = "Data through " + monthName(D.meta.data_through) + " · forecast window " +
    monthName(addMonths(D.meta.data_through, 1)) + " – " + monthName(addMonths(D.meta.data_through, 3)) + " · built " + D.meta.built;

  // ---------------------------------------------------------------- cards
  function sparkline(svg, vals, w, h) {
    const mn = Math.min(...vals), mx = Math.max(...vals);
    const pts = vals.map((v, i) => [(i / (vals.length - 1)) * w, h - 2 - ((v - mn) / (mx - mn || 1)) * (h - 4)]);
    el("polyline", { points: pts.map((p) => p.join(",")).join(" "), fill: "none", stroke: "#0f6b63", "stroke-width": 1.6 }, svg);
  }
  const cards = $("cards");
  const base = D.eval.when.base_rate;
  COMS.forEach((c) => {
    const meta = D.meta.commodities[c], h = D.national.history[c], p = D.national.prob_now[c];
    const color = p < 0.15 ? "#0f6b63" : p < 0.3 ? "#b45309" : "#b91c1c";
    const card = document.createElement("div");
    card.className = "card";
    const last = h.price[h.price.length - 1];
    card.innerHTML = `<h3>${meta.label}</h3><div class="price">national avg ${last.toFixed(1)} ${meta.unit}</div>
      <div class="pct" style="color:${color}">${pct(p)}</div>
      <div class="meter" role="img" aria-label="risk ${pct(p)}"><b style="width:${Math.min(p / 0.5, 1) * 100}%;background:${color}"></b></div>
      <div class="meter-label"><span>${(p / base).toFixed(1)}× the usual</span><span>risk of ≥10% rise</span></div>`;
    const s = el("svg", { viewBox: "0 0 200 36", width: "100%", height: 36, "aria-hidden": "true" });
    s.style.marginTop = "8px";
    sparkline(s, h.price.slice(-60), 200, 36);
    card.appendChild(s);
    cards.appendChild(card);
  });

  // ---------------------------------------------------------------- tabs
  const tabs = $("tabs");
  COMS.forEach((c) => {
    const b = document.createElement("button");
    b.className = "tab"; b.type = "button"; b.setAttribute("role", "tab");
    b.textContent = D.meta.commodities[c].label;
    b.onclick = () => { current = c; render(); };
    b.dataset.c = c;
    tabs.appendChild(b);
  });

  // ---------------------------------------------------------------- map
  const lons = [], lats = [];
  D.outline.forEach((d) => d.polys.forEach((r) => r.forEach(([x, y]) => { lons.push(x); lats.push(y); })));
  const lon0 = Math.min(...lons), lon1 = Math.max(...lons), lat0 = Math.min(...lats), lat1 = Math.max(...lats);
  const kx = Math.cos(((lat0 + lat1) / 2) * Math.PI / 180);
  const W = 400, pad = 12;
  const sc = (W - 2 * pad) / ((lon1 - lon0) * kx);
  const H = Math.ceil((lat1 - lat0) * sc + 2 * pad);
  $("map").setAttribute("viewBox", "0 0 " + W + " " + H);
  const X = (lon) => pad + (lon - lon0) * kx * sc;
  const Y = (lat) => pad + (lat1 - lat) * sc;
  const lerp = (a, b, t) => a + (b - a) * t;
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const mix = (c1, c2, t) => { const a = hex(c1), b = hex(c2); return "rgb(" + a.map((v, i) => Math.round(lerp(v, b[i], t))).join(",") + ")"; };
  const diverge = (v) => (v >= 0 ? mix("#e9e6dc", "#c2410c", Math.min(v, 1)) : mix("#e9e6dc", "#1d5fa8", Math.min(-v, 1)));

  function drawMap() {
    const svg = $("map"); svg.innerHTML = "";
    D.outline.forEach((d) => {
      const path = d.polys.map((r) => "M" + r.map(([x, y]) => X(x).toFixed(1) + " " + Y(y).toFixed(1)).join("L") + "Z").join("");
      el("path", { d: path, fill: "#f4f2ea", stroke: "#cfcabc", "stroke-width": 1 }, svg);
    });
    const rows = D.markets.filter((m) => m.score[current] !== undefined);
    const sorted = rows.map((m) => Math.abs(m.score[current])).sort((a, b) => a - b);
    const cap = sorted[Math.floor(sorted.length * 0.95)] || 1;
    const tip = $("tip"), box = svg.parentElement;
    rows.forEach((m) => {
      const c = el("circle", { cx: X(m.lon), cy: Y(m.lat), r: 4.6, fill: diverge(m.score[current] / cap), stroke: "#fff", "stroke-width": 0.8, tabindex: 0 }, svg);
      el("title", {}, c, `${m.name}: ${sgn(m.score[current], 1)} pts vs national`);
      const show = (ev) => {
        const r = box.getBoundingClientRect();
        tip.hidden = false;
        tip.innerHTML = `<b>${m.name}</b> (${m.adm1})<br>${sgn(m.score[current], 1)} pts vs national · now ${m.price[current] ?? "–"} ${D.meta.commodities[current].unit}`;
        tip.style.left = Math.min(ev.clientX - r.left + 12, r.width - 190) + "px";
        tip.style.top = ev.clientY - r.top + 12 + "px";
      };
      c.addEventListener("pointermove", show); c.addEventListener("pointerleave", () => (tip.hidden = true));
      c.addEventListener("focus", () => { const b = c.getBoundingClientRect(); show({ clientX: b.left, clientY: b.top }); });
      c.addEventListener("blur", () => (tip.hidden = true));
    });
    const fmt = (m) => `<li><span>${m.name} <small class="muted">${m.adm1}</small></span><span class="v">${sgn(m.score[current], 1)} pts</span></li>`;
    const s = rows.slice().sort((a, b) => b.score[current] - a.score[current]);
    $("top").innerHTML = s.slice(0, 8).map(fmt).join("");
    $("bottom").innerHTML = s.slice(-8).reverse().map(fmt).join("");
  }

  // ---------------------------------------------------------------- history chart
  function drawHistory() {
    const svg = $("hist"); svg.innerHTML = "";
    const h = D.national.history[current];
    const n = h.dates.length, L = 56, R = 14, T = 14, B = 26, w = 900 - L - R;
    const x = (i) => L + (i / (n - 1)) * w;
    // top panel: price
    const topH = 150, mn = Math.min(...h.price), mx = Math.max(...h.price);
    const yp = (v) => T + topH - ((v - mn) / (mx - mn || 1)) * topH;
    // risk panel
    const rTop = T + topH + 36, rH = 90;
    const rmax = Math.max(0.5, ...h.risk.filter((v) => v !== null));
    const yr = (v) => rTop + rH - (v / rmax) * rH;
    for (let i = 0; i < n; i++) if (h.spike[i] === 1) el("rect", { x: x(i) - w / n / 2, y: rTop, width: w / n + 0.5, height: rH, fill: "#c2410c", opacity: 0.18 }, svg);
    // grid + axes
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      const v = mn + t * (mx - mn);
      el("line", { x1: L, x2: L + w, y1: yp(v), y2: yp(v), stroke: "#eee9dc" }, svg);
      el("text", { x: L - 6, y: yp(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#5f6670" }, svg, v.toFixed(0));
    });
    for (let yr0 = 2008; yr0 <= 2026; yr0 += 2) {
      const i = h.dates.indexOf(yr0 + "-01"); if (i < 0) continue;
      el("text", { x: x(i), y: 346, "text-anchor": "middle", "font-size": 11, fill: "#5f6670" }, svg, String(yr0));
      el("line", { x1: x(i), x2: x(i), y1: rTop + rH, y2: rTop + rH + 4, stroke: "#9aa0a8" }, svg);
    }
    el("polyline", { points: h.price.map((v, i) => x(i).toFixed(1) + "," + yp(v).toFixed(1)).join(" "), fill: "none", stroke: "#1c2024", "stroke-width": 1.7 }, svg);
    el("text", { x: L, y: T - 2, "font-size": 11, fill: "#5f6670" }, svg, "national price (" + D.meta.commodities[current].unit + ")");
    el("text", { x: L, y: rTop - 6, "font-size": 11, fill: "#5f6670" }, svg, "out-of-sample risk of ≥10% rise within 3 months (shaded: it really happened)");
    el("line", { x1: L, x2: L + w, y1: yr(base), y2: yr(base), stroke: "#9aa0a8", "stroke-dasharray": "4 3" }, svg);
    el("text", { x: L + 4, y: yr(base) - 3, "font-size": 10, fill: "#5f6670" }, svg, "long-run average " + pct(base));
    [0, 0.25, 0.5].forEach((v) => { if (v <= rmax) el("text", { x: L - 6, y: yr(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#5f6670" }, svg, pct(v)); });
    const pts = h.risk.map((v, i) => (v === null ? null : x(i).toFixed(1) + "," + yr(v).toFixed(1))).filter(Boolean);
    el("polyline", { points: pts.join(" "), fill: "none", stroke: "#0f6b63", "stroke-width": 1.8 }, svg);
  }

  // ---------------------------------------------------------------- bar charts
  function bars(svgId, rows, opts) {
    const svg = $(svgId); svg.innerHTML = "";
    const L = 150, R = 50, T = 12, rowH = 30, w = 440 - L - R;
    const mn = Math.min(0, ...rows.map((r) => r.v)), mx = Math.max(...rows.map((r) => r.v)) * 1.1;
    const xs = (v) => L + ((v - mn) / (mx - mn)) * w;
    rows.forEach((r, i) => {
      const y = T + i * rowH;
      el("text", { x: L - 8, y: y + 15, "text-anchor": "end", "font-size": 12, fill: "#1c2024" }, svg, r.label);
      el("rect", { x: Math.min(xs(0), xs(r.v)), y: y + 3, width: Math.abs(xs(r.v) - xs(0)), height: 18, rx: 3, fill: r.hi ? "#0f6b63" : "#a7b5b3" }, svg);
      el("text", { x: xs(Math.max(r.v, 0)) + 5, y: y + 16, "font-size": 12, fill: "#1c2024" }, svg, r.v.toFixed(opts.d));
    });
    if (opts.ref !== undefined) {
      el("line", { x1: xs(opts.ref), x2: xs(opts.ref), y1: T - 4, y2: T + rows.length * rowH, stroke: "#b91c1c", "stroke-dasharray": "4 3" }, svg);
      el("text", { x: xs(opts.ref), y: T + rows.length * rowH + 12, "text-anchor": "middle", "font-size": 10, fill: "#b91c1c" }, svg, opts.refLabel);
    }
    if (opts.zero) el("line", { x1: xs(0), x2: xs(0), y1: T - 4, y2: T + rows.length * rowH, stroke: "#9aa0a8" }, svg);
  }

  const W_ = {}; D.eval.when.table.forEach((r) => (W_[r.model] = r));
  const WH = {}; D.eval.where.table.forEach((r) => (WH[r.model] = r));
  const cmpWhen = (a, b) => D.eval.when.compare.find((c) => c.a === a && c.b === b);
  const cmpWhere = (a, b) => D.eval.where.compare.find((c) => c.a === a && c.b === b);
  const ci = (c, d = 3) => `${sgn(c.diff ?? c.mean, d)} (95% CI ${sgn(c.lo, d)} to ${sgn(c.hi, d)})`;

  bars("bar-when", [
    ["persistence", "Last 3-month change"], ["momentum", "Momentum (logistic)"], ["momentum+fx", "+ exchange rate"],
    ["momentum+global", "+ world prices"], ["momentum+fx+global", "+ both"], ["all", "All features"],
  ].map(([k, l]) => ({ label: l, v: W_[k].ap, hi: k === "momentum" })), { d: 3, ref: D.eval.when.base_rate, refLabel: "random " + D.eval.when.base_rate.toFixed(2) });
  $("note-when").textContent = `${D.eval.when.n} national commodity-months, ${D.eval.when.table.length} models. Differences between bars are within the noise (see findings).`;

  bars("bar-where", [
    ["mean_reversion", "Catch-up rule"], ["lgbm_own", "LightGBM, own history"], ["lgbm_own+neighbours", "+ neighbour markets"],
    ["lgbm_geo", "+ geography"], ["neighbours", "Neighbours only"], ["momentum", "Follow momentum"],
  ].map(([k, l]) => ({ label: l, v: WH[k].mean, hi: k === "lgbm_own" })), { d: 3, zero: true });
  $("note-where").textContent = `Mean over ${WH.lgbm_own.count} months of the rank correlation between predicted and realised relative 3-month change.`;

  // ---------------------------------------------------------------- findings
  const wv = D.eval.waves, rawT = {}; D.eval.raw_check.table.forEach((r) => (rawT[r.model] = r));
  const nz = D.eval.noise.raw;
  const live = D.live_check.per_commodity;
  const liveKey = COMS.find((c) => live[c] && live[c].spearman !== undefined);
  const items = [
    ["", "Price spikes are mostly national waves.",
      `${pct(wv.spike_obs_in_waves_ge50)} of market-level spikes happened in months when at least half of all markets spiked together, and the month alone explains ${pct(wv.variance_explained_by_commodity_month)} of who spikes.`],
    ["neg", "Timing the wave is hard, and nothing beat plain momentum.",
      `The exchange rate added ${ci(cmpWhen("momentum+fx", "momentum"), 3)} average precision, and world prices ${ci(cmpWhen("momentum+global", "momentum"), 3)}. Both intervals include zero. With about eight independent episodes since 2014, the data cannot support a stronger claim.`],
    ["", "Ranking markets works, and it is statistically clear.",
      `Predicted vs realised relative change: mean rank correlation ${WH.lgbm_own.mean.toFixed(2)}, ${ci(cmpWhere("lgbm_own", "mean_reversion"), 3)} better than the simple catch-up rule. Markets that lag their peers and sit below their own 12-month trend tend to catch up.`],
    ["", "It is not an artifact of the gap-filling.",
      `On real WFP observations only (${D.eval.raw_check.months} months, ${D.eval.raw_check.n_rows.toLocaleString()} market-months) the rank correlation is ${rawT.lgbm_own.mean.toFixed(2)}. Excluding the starting month from the target to rule out one-off price noise, the catch-up signal falls only from ${nz.raw_full_rel[0].toFixed(2)} to ${nz.raw_gap_rel[0].toFixed(2)}.`],
    ["neg", "Neighbouring markets and geography add almost nothing.",
      `Adding neighbour markets changes the score by ${ci(cmpWhere("lgbm_own+neighbours", "lgbm_own"), 3)}; distance to Dhaka and coordinates add nothing. The gap-filled data already shares information across space, so this is a limit of the data, not proof that prices do not diffuse.`],
  ];
  if (liveKey) {
    const l = live[liveKey];
    items.push(["neg", "Live check after the data ended: promising direction, too small to conclude.",
      `WFP later published ${monthName(D.live_check.target)} prices for ${l.n} ${D.meta.commodities[liveKey].label.toLowerCase()} markets: the national price moved ${l.national_change_pct > 0 ? "+" : ""}${l.national_change_pct}% (no spike), and the market ranking correlated ${l.spearman.toFixed(2)} with what happened. One commodity, one window.`]);
  }
  $("find-list").innerHTML = items.map(([c, t, b]) => `<div class="finding ${c}"><b>${t}</b><span>${b}</span></div>`).join("");

  $("limits-list").innerHTML = [
    "Most market-months before 2024 are <strong>machine-learning estimates</strong>, not surveys. The World Bank copies real WFP observations through unchanged and fills the rest.",
    "National timing rests on <strong>about eight independent episodes</strong>. Treat the risk percentages as a baseline estimate.",
    "The test uses the <strong>final revised data</strong>. In real time, the latest months get revised, so live performance would be somewhat worse.",
    "The ranking is <strong>relative</strong>: it says which markets will move more than the national average, not by how much prices will change.",
    "A 10% rise in three months is a modelling choice. It matches routine food-inflation language but is not an official definition.",
    "The data ends in " + monthName(D.meta.data_through) + ". This page is a snapshot, not a live feed.",
  ].map((t) => "<li>" + t + "</li>").join("");

  // ---------------------------------------------------------------- render
  function render() {
    tabs.querySelectorAll(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.c === current)));
    drawMap(); drawHistory();
  }
  render();
})();
