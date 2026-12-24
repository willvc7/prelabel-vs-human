/* 測試集評估：216 張測試圖、15 組實驗的官方預測（640 輸入）。
 * 指標在瀏覽器內重算（metrics.js，與 YOLOv7 test.py 相同規則），
 * 信賴區間由 Web Worker 做 1000 次配對 bootstrap。 */
(() => {
  "use strict";

  const DATA_URL = "eval/data.json?v=13";
  const ZH = { buffalo: "水牛", elephant: "大象", rhino: "犀牛", zebra: "斑馬", person: "人", bird: "鳥", vehicle: "車" };
  // 系列色：依角色固定（A＝主要模型、B＝對照模型），不隨選擇改變
  const SERIES = { a: "#257de0", b: "#f47230" };
  const STATUS = { tp: "#0aac23", fp: "#dc3c3d", fn: "#f18a59" };
  const INK = "#1f2620", MUTED = "#5f6a60", GRID = "#e7e7e7", AXIS = "#c2c2c2";
  const N_BOOT = 1000, SEED = 42;
  const SVGNS = "http://www.w3.org/2000/svg";

  const $ = (id) => document.getElementById(id);
  const S = {
    data: null, A: "E2v3_s0", B: "E0_s0", cls: -1, conf: 0.25, filter: "all", table: false,
    preps: {}, points: {}, boot: {}, reviews: {}, list: [], open: -1, started: false, imgCache: new Map(),
  };
  let worker = null, reqSeq = 0;
  const pendingBoot = new Map();     // key -> progress
  const bootErr = new Set();         // 計算失敗的 key

  // ---- 小工具 -----------------------------------------------------------------
  const el = (tag, attrs = {}, text) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v; else if (v !== undefined && v !== null) n.setAttribute(k, v);
    }
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const svg = (tag, attrs = {}) => {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const f3 = (v) => (Number.isFinite(v) ? v.toFixed(3) : "—");
  const signed = (v) => (Number.isFinite(v) ? (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3) : "—");
  const runLabel = (k) => (S.data ? S.data.runs[k].label : k);
  const className = (c) => (c < 0 ? "全部類別" : S.data.names[c]);

  function prep(run) {
    if (!S.preps[run]) S.preps[run] = Metrics.prepareRun(S.data, run);
    return S.preps[run];
  }
  function point(run) {
    if (!S.points[run]) S.points[run] = Metrics.summarize(prep(run), null);
    return S.points[run];
  }
  const bootKey = () => `${S.A}|${S.B || ""}`;

  // ---- Tooltip ----------------------------------------------------------------
  const tip = $("tooltip");
  function showTip(ev, rows) {
    tip.replaceChildren();
    for (const r of rows) {
      const line = el("div", { class: "tipRow" });
      if (r.color) line.appendChild(el("span", { class: "tipKey", style: `background:${r.color}` }));
      if (r.value !== undefined) line.appendChild(el("strong", {}, r.value));
      if (r.text) line.appendChild(el("span", {}, r.text));
      tip.appendChild(line);
    }
    tip.hidden = false;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ---- Bootstrap（Web Worker） --------------------------------------------------
  function requestBoot() {
    const key = bootKey();
    if (S.boot[key] || pendingBoot.has(key)) return;
    if (!worker) {
      worker = new Worker("eval-worker.js?v=12");
      worker.onmessage = (e) => {
        const { key: k, progress, result, error } = e.data;
        if (progress !== undefined) { pendingBoot.set(k, progress); if (k === bootKey()) renderKpis(); return; }
        pendingBoot.delete(k);
        if (error) { console.error(error); bootErr.add(k); if (k === bootKey()) renderKpis(); return; }
        S.boot[k] = result;
        if (k === bootKey()) { renderKpis(); renderAp(); }
      };
    }
    pendingBoot.set(key, 0);
    const id = ++reqSeq;
    worker.postMessage({ id, key, url: new URL(DATA_URL, location.href).href, runA: S.A, runB: S.B || null, nBoot: N_BOOT, seed: SEED });
  }

  // ---- 指標卡 -----------------------------------------------------------------
  function renderKpis() {
    const box = $("evKpis");
    box.replaceChildren();
    if (!S.data) { box.appendChild(el("p", { class: "muted" }, "載入測試集資料…")); return; }
    const boot = S.boot[bootKey()];
    const prog = pendingBoot.get(bootKey());
    const c = S.cls;
    const metric = c < 0 ? "mAP@.5:.95" : `AP@.5:.95 · ${className(c)}`;
    const ciText = (ci, fmt = f3) => {
      if (ci) return `95% CI ${fmt(ci[0])} – ${fmt(ci[1])}`;
      if (bootErr.has(bootKey())) return "無法計算 95% CI";
      return prog !== undefined ? `計算 95% CI… ${Math.round(prog * 100)}%` : "";
    };
    const val = (run) => (c < 0 ? point(run).map : point(run).perClass[c]);

    const tile = (key, run, ci) => {
      const t = el("div", { class: "kpi" });
      const lab = el("div", { class: "kpiLabel" });
      lab.appendChild(el("span", { class: "key", style: `background:${SERIES[key]}` }));
      lab.appendChild(el("span", {}, `${runLabel(run)} · ${metric}`));
      t.appendChild(lab);
      t.appendChild(el("div", { class: "kpiValue" }, f3(val(run))));
      t.appendChild(el("div", { class: "kpiSub" }, ciText(ci)));
      return t;
    };
    box.appendChild(tile("a", S.A, boot && (c < 0 ? boot.mapA : boot.perClassA[c])));
    if (S.B) {
      box.appendChild(tile("b", S.B, boot && (c < 0 ? boot.mapB : boot.perClassB[c])));
      const d = val(S.A) - val(S.B);
      const ci = boot && (c < 0 ? boot.diff : boot.perClassDiff[c]);
      const t = el("div", { class: "kpi" });
      t.appendChild(el("div", { class: "kpiLabel" }, `差值（配對 bootstrap）`));
      t.appendChild(el("div", { class: "kpiValue" }, signed(d)));
      t.appendChild(el("div", { class: "kpiSub" }, ciText(ci, signed)));
      if (ci && Number.isFinite(ci[0])) {
        const sig = ci[0] > 0 || ci[1] < 0;
        const v = el("div", { class: "verdict" + (sig ? " sig" : "") });
        v.appendChild(el("span", { "aria-hidden": "true" }, sig ? "✓" : "–"));
        v.appendChild(el("span", {}, sig ? "信賴區間不含 0" : "信賴區間含 0，差異不明確"));
        t.appendChild(v);
      }
      box.appendChild(t);
    }
  }

  // ---- 圖例（系列） -------------------------------------------------------------
  function renderKeys() {
    for (const id of ["evKeyAp", "evKeyPr"]) {
      const k = $(id);
      k.replaceChildren();
      const add = (color, text) => {
        const s = el("span", { class: "sk" });
        s.appendChild(el("span", { class: "key", style: `background:${color}` }));
        s.appendChild(el("span", {}, text));
        k.appendChild(s);
      };
      add(SERIES.a, runLabel(S.A));
      if (S.B) add(SERIES.b, runLabel(S.B));
    }
    document.querySelector(".field .key.a").style.background = SERIES.a;
    document.querySelector(".field .key.b").style.background = S.B ? SERIES.b : "transparent";
  }

  // ---- 各類別 AP 長條圖 ---------------------------------------------------------
  function roundTopBar(x, y, w, y0) {
    const r = Math.min(4, (y0 - y) / 2, w / 2);
    if (y0 - y <= 0.5) return `M${x},${y0}H${x + w}`;
    return `M${x},${y0}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y0}Z`;
  }

  function renderAp() {
    const box = $("evAp");
    box.replaceChildren();
    if (!S.data) return;
    const names = S.data.names;
    const boot = S.boot[bootKey()];
    const pa = point(S.A), pb = S.B ? point(S.B) : null;

    if (S.table) {
      const t = el("table", { class: "dataTable" });
      const head = el("tr");
      ["類別", `${runLabel(S.A)}`, "95% CI"].concat(S.B ? [`${runLabel(S.B)}`, "95% CI", "差值"] : [])
        .forEach((h) => head.appendChild(el("th", {}, h)));
      t.appendChild(el("thead")).appendChild(head);
      const tb = t.appendChild(el("tbody"));
      names.forEach((n, c) => {
        const tr = el("tr");
        const ci = (arr) => (arr && Number.isFinite(arr[c][0]) ? `${f3(arr[c][0])} – ${f3(arr[c][1])}` : "—");
        [n, f3(pa.perClass[c]), ci(boot && boot.perClassA)]
          .concat(S.B ? [f3(pb.perClass[c]), ci(boot && boot.perClassB), signed(pa.perClass[c] - pb.perClass[c])] : [])
          .forEach((v, i) => tr.appendChild(el(i ? "td" : "th", {}, v)));
        tb.appendChild(tr);
      });
      box.appendChild(t);
      return;
    }

    const W = Math.max(300, box.clientWidth), H = 250;
    const m = { l: 36, r: 6, t: 10, b: 28 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const y = (v) => m.t + (1 - v) * ph;
    const s = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "各類別 AP 長條圖" });

    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      s.appendChild(svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? AXIS : GRID, "stroke-width": 1 }));
      const tx = svg("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" });
      tx.textContent = v.toFixed(2).replace(/0$/, "").replace(/\.$/, "");
      s.appendChild(tx);
    });

    const band = pw / names.length;
    const series = [{ key: "a", p: pa, ci: boot && boot.perClassA }];
    if (pb) series.push({ key: "b", p: pb, ci: boot && boot.perClassB });
    const bw = Math.min(24, band * 0.3), gap = 2;
    const gw = series.length * bw + (series.length - 1) * gap;

    names.forEach((n, c) => {
      const g = svg("g", { class: "bandGroup", opacity: S.cls >= 0 && S.cls !== c ? 0.35 : 1 });
      const bx = m.l + c * band + (band - gw) / 2;
      series.forEach((se, i) => {
        const v = se.p.perClass[c];
        if (!Number.isFinite(v)) return;
        const x = bx + i * (bw + gap);
        g.appendChild(svg("path", { d: roundTopBar(x, y(v), bw, y(0)), fill: SERIES[se.key] }));
        if (se.ci && Number.isFinite(se.ci[c][0])) {
          const cx = x + bw / 2, lo = y(se.ci[c][0]), hi = y(se.ci[c][1]);
          g.appendChild(svg("path", { d: `M${cx},${lo}V${hi}M${cx - 3},${lo}H${cx + 3}M${cx - 3},${hi}H${cx + 3}`, stroke: INK, "stroke-width": 1, fill: "none", opacity: 0.7 }));
        }
      });
      const lab = svg("text", { x: m.l + c * band + band / 2, y: H - 9, "text-anchor": "middle", class: "tick" + (S.cls === c ? " on" : "") });
      lab.textContent = band < 60 ? (ZH[n] || n) : n;     // 欄寬不足時用較短的中文名稱，避免重疊
      g.appendChild(lab);
      // 命中區：整個類別欄位（比長條大），提示框列出每個系列
      const hit = svg("rect", { x: m.l + c * band, y: m.t, width: band, height: ph + m.b, fill: "transparent", tabindex: 0, role: "button", "aria-label": `${n}：點選以篩選` });
      const rows = () => {
        const r = [{ text: `${n}（${ZH[n] || ""}）` }];
        series.forEach((se) => {
          const ci = se.ci && Number.isFinite(se.ci[c][0]) ? `  95% CI ${f3(se.ci[c][0])}–${f3(se.ci[c][1])}` : "";
          r.push({ color: SERIES[se.key], value: f3(se.p.perClass[c]), text: `${runLabel(se.key === "a" ? S.A : S.B)}${ci}` });
        });
        return r;
      };
      hit.addEventListener("mousemove", (ev) => showTip(ev, rows()));
      hit.addEventListener("mouseleave", hideTip);
      const pick = () => { hideTip(); setClass(S.cls === c ? -1 : c); };
      hit.addEventListener("click", pick);
      hit.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } });
      g.appendChild(hit);
      s.appendChild(g);
    });
    box.appendChild(s);
  }

  // ---- PR 曲線 ----------------------------------------------------------------
  function prClass() {
    if (S.cls >= 0) return { c: S.cls, auto: false };
    const pa = point(S.A).perClass, pb = S.B ? point(S.B).perClass : null;
    let best = 0, bc = 0;
    pa.forEach((v, c) => {
      const score = pb ? Math.abs(v - pb[c]) : 1 - v;          // 有對照：差距最大；沒有：最弱的類別
      if (score > best) { best = score; bc = c; }
    });
    return { c: bc, auto: true };
  }

  function renderPr() {
    const box = $("evPr");
    box.replaceChildren();
    if (!S.data) return;
    const { c, auto } = prClass();
    $("evPrTitle").textContent = `PR 曲線 · ${className(c)}（IoU 0.5）` + (auto ? (S.B ? " · 差距最大的類別" : " · 最弱的類別") : "");
    const curves = [{ key: "a", pts: Metrics.prCurve(prep(S.A), c), run: S.A }];
    if (S.B) curves.push({ key: "b", pts: Metrics.prCurve(prep(S.B), c), run: S.B });

    const W = Math.max(300, box.clientWidth), H = 250;
    const m = { l: 36, r: 12, t: 10, b: 34 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const x = (v) => m.l + v * pw, y = (v) => m.t + (1 - v) * ph;
    const s = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "PR 曲線" });
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      s.appendChild(svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? AXIS : GRID }));
      s.appendChild(svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: m.t + ph, stroke: v === 0 ? AXIS : GRID }));
      const ty = svg("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" });
      ty.textContent = v.toFixed(2).replace(/0$/, "").replace(/\.$/, "");
      const tx = svg("text", { x: x(v), y: m.t + ph + 15, "text-anchor": "middle", class: "tick" });
      tx.textContent = ty.textContent;
      s.append(ty, tx);
    });
    const xt = svg("text", { x: m.l + pw / 2, y: H - 3, "text-anchor": "middle", class: "tick" }); xt.textContent = "Recall";
    s.appendChild(xt);
    const yt = svg("text", { x: 10, y: m.t + ph / 2, "text-anchor": "middle", class: "tick", transform: `rotate(-90 10 ${m.t + ph / 2})` }); yt.textContent = "Precision";
    s.appendChild(yt);

    curves.forEach((cv) => {
      if (!cv.pts.length) return;
      // 包絡線是階梯：在每個 recall 點水平延伸
      let d = `M${x(cv.pts[0][0])},${y(cv.pts[0][1])}`;
      for (let i = 1; i < cv.pts.length; i++) d += `H${x(cv.pts[i][0])}V${y(cv.pts[i][1])}`;
      s.appendChild(svg("path", { d, fill: "none", stroke: SERIES[cv.key], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      const lastPt = cv.pts[cv.pts.length - 1];
      s.appendChild(svg("circle", { cx: x(lastPt[0]), cy: y(lastPt[1]), r: 4, fill: SERIES[cv.key], stroke: "#fff", "stroke-width": 2 }));
    });

    // 十字線與提示框
    const cross = svg("line", { y1: m.t, y2: m.t + ph, stroke: MUTED, "stroke-width": 1, visibility: "hidden" });
    s.appendChild(cross);
    const hit = svg("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
    const precAt = (pts, r) => {
      for (const p of pts) if (p[0] >= r - 1e-12) return p[1];
      return NaN;
    };
    hit.addEventListener("mousemove", (ev) => {
      const rect = s.getBoundingClientRect();
      const r = Math.min(1, Math.max(0, (ev.clientX - rect.left - m.l) / pw));
      cross.setAttribute("x1", x(r)); cross.setAttribute("x2", x(r)); cross.setAttribute("visibility", "visible");
      const rows = [{ text: `Recall ${r.toFixed(2)}` }];
      curves.forEach((cv) => {
        const p = precAt(cv.pts, r);
        rows.push({ color: SERIES[cv.key], value: Number.isFinite(p) ? p.toFixed(3) : "—", text: `${runLabel(cv.run)}${Number.isFinite(p) ? "" : "（未達此 recall）"}` });
      });
      showTip(ev, rows);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    s.appendChild(hit);
    box.appendChild(s);
  }

  // ---- 圖片清單 ---------------------------------------------------------------
  function reviews(run) {
    const key = `${run}|${S.conf}|${S.cls}`;
    if (!S.reviews[key]) {
      const preds = S.data.runs[run].preds;
      S.reviews[key] = S.data.images.map((im, i) => Metrics.reviewImage(im.gt, preds[i], S.conf, S.cls));
    }
    return S.reviews[key];
  }

  function buildList() {
    const ra = reviews(S.A), rb = S.B ? reviews(S.B) : null;
    const err = (r) => r.fp.length + r.fn.length;
    let idx = S.data.images.map((_, i) => i);
    if (S.cls >= 0) {
      idx = idx.filter((i) => {
        const a = ra[i], b = rb && rb[i];
        return a.tp.length + a.fp.length + a.fn.length > 0 || (b && b.tp.length + b.fp.length + b.fn.length > 0);
      });
    }
    if (S.filter === "err") idx = idx.filter((i) => err(ra[i]) > 0 || (rb && err(rb[i]) > 0));
    if (S.filter === "diff" && rb) idx = idx.filter((i) => ra[i].fp.length !== rb[i].fp.length || ra[i].fn.length !== rb[i].fn.length || ra[i].tp.length !== rb[i].tp.length);
    // 排序：有對照時，A 比 B 好最多的排前面；否則錯誤最多的排前面
    idx.sort((p, q) => {
      const d = rb ? (err(rb[q]) - err(ra[q])) - (err(rb[p]) - err(ra[p])) : 0;
      return d || err(ra[q]) - err(ra[p]) || p - q;
    });
    S.list = idx;
  }

  function errLine(key, run, r) {
    const line = el("span", { class: "errLine" });
    line.appendChild(el("span", { class: "key", style: `background:${SERIES[key]}`, title: runLabel(run) }));
    if (!r.fp.length && !r.fn.length) {
      line.appendChild(el("span", { class: "ok" }, "✓ 全對"));
    } else {
      if (r.fp.length) { const s = el("span", { class: "cnt" }); s.appendChild(el("span", { class: "sbox fp" })); s.appendChild(el("span", {}, `FP ${r.fp.length}`)); line.appendChild(s); }
      if (r.fn.length) { const s = el("span", { class: "cnt" }); s.appendChild(el("span", { class: "sbox fn" })); s.appendChild(el("span", {}, `FN ${r.fn.length}`)); line.appendChild(s); }
    }
    return line;
  }

  function renderGrid() {
    const box = $("evGrid");
    box.replaceChildren();
    if (!S.data) return;
    buildList();
    $("evGridTitle").textContent = `測試圖片 · ${S.list.length} 張` + (S.B ? "（依「A 比 B 少犯的錯」排序）" : "（依錯誤數排序）");
    const ra = reviews(S.A), rb = S.B ? reviews(S.B) : null;
    const frag = document.createDocumentFragment();
    S.list.forEach((i, pos) => {
      const im = S.data.images[i];
      const b = el("button", { type: "button", class: "thumb" });
      b.appendChild(el("img", { src: `eval/images/${im.file}`, alt: im.id, loading: "lazy", width: im.w, height: im.h }));
      const meta = el("span", { class: "thumbMeta" });
      meta.appendChild(errLine("a", S.A, ra[i]));
      if (rb) meta.appendChild(errLine("b", S.B, rb[i]));
      b.appendChild(meta);
      b.addEventListener("click", () => openDetail(pos));
      frag.appendChild(b);
    });
    if (!S.list.length) box.appendChild(el("p", { class: "muted" }, "沒有符合條件的圖片。"));
    box.appendChild(frag);
  }

  // ---- 單張檢視 ---------------------------------------------------------------
  function loadImg(file) {
    if (!S.imgCache.has(file)) {
      S.imgCache.set(file, new Promise((res, rej) => {
        const im = new Image();
        im.onload = () => res(im); im.onerror = rej;
        im.src = `eval/images/${file}`;
      }));
    }
    return S.imgCache.get(file);
  }

  function drawReview(cv, img, r) {
    const W = img.naturalWidth, H = img.naturalHeight;
    cv.width = W; cv.height = H;
    const g = cv.getContext("2d");
    g.drawImage(img, 0, 0);
    const m = Math.min(W, H);
    const lw = Math.max(2, Math.round(m / 220)), font = Math.max(11, Math.round(m / 34));
    g.font = `700 ${font}px "Noto Sans TC", "Microsoft JhengHei", sans-serif`;
    g.textBaseline = "top";
    const box = (b, color, dashed, label) => {
      const [x1, y1, x2, y2] = b.map((v, k) => v * (k % 2 ? H : W));
      g.lineWidth = lw; g.strokeStyle = color;
      g.setLineDash(dashed ? [lw * 3, lw * 2] : []);
      g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      g.setLineDash([]);
      const tw = g.measureText(label).width + 8, th = font + 4;
      const lx = Math.min(Math.max(0, x1), W - tw), ly = y1 - th >= 0 ? y1 - th : y1;
      g.fillStyle = color; g.fillRect(lx, ly, tw, th);
      g.fillStyle = "#fff"; g.fillText(label, lx + 4, ly + 2);
    };
    const names = S.data.names;
    r.fn.forEach((t) => box(t.slice(1), STATUS.fn, true, `FN ${names[t[0]]}`));
    r.fp.forEach((p) => box(p.slice(2), STATUS.fp, false, `FP ${names[p[0]]} ${p[1].toFixed(2)}`));
    r.tp.forEach((p) => box(p.slice(2), STATUS.tp, false, `TP ${names[p[0]]} ${p[1].toFixed(2)}`));
  }

  async function openDetail(pos) {
    if (pos < 0 || pos >= S.list.length) return;
    S.open = pos;
    const i = S.list[pos], im = S.data.images[i];
    $("evDlgTitle").textContent = `${im.id}（${pos + 1} / ${S.list.length}）`;
    const body = $("evDlgBody");
    body.replaceChildren();
    const runs = [["a", S.A]];
    if (S.B) runs.push(["b", S.B]);
    const figs = runs.map(([key, run]) => {
      const fig = el("figure", { class: "reviewFig" });
      const cv = el("canvas");
      const r = reviews(run)[i];
      const cap = el("figcaption");
      cap.appendChild(el("span", { class: "key", style: `background:${SERIES[key]}` }));
      cap.appendChild(el("strong", {}, runLabel(run)));
      cap.appendChild(el("span", {}, `TP ${r.tp.length} · FP ${r.fp.length} · FN ${r.fn.length}`));
      fig.append(cv, cap);
      body.appendChild(fig);
      return { cv, r };
    });
    const dlg = $("evDialog");
    if (!dlg.open) dlg.showModal();
    const img = await loadImg(im.file);
    if (S.open !== pos) return;
    figs.forEach(({ cv, r }) => drawReview(cv, img, r));
  }

  function bindDialog() {
    const dlg = $("evDialog");
    $("evClose").addEventListener("click", () => dlg.close());
    $("evPrev").addEventListener("click", () => openDetail(S.open - 1));
    $("evNext").addEventListener("click", () => openDetail(S.open + 1));
    dlg.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { e.preventDefault(); openDetail(S.open - 1); }
      if (e.key === "ArrowRight") { e.preventDefault(); openDetail(S.open + 1); }
    });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });   // 點背景關閉
  }

  // ---- 控制項 -----------------------------------------------------------------
  function setClass(c) {
    S.cls = c;
    $("evCls").value = String(c);
    renderAll(false);
  }

  function fillSelects() {
    const a = $("evA"), b = $("evB"), cs = $("evCls");
    const runs = Object.keys(S.data.runs);
    a.replaceChildren(...runs.map((k) => el("option", { value: k }, runLabel(k))));
    b.replaceChildren(el("option", { value: "" }, "無對照"), ...runs.map((k) => el("option", { value: k }, runLabel(k))));
    cs.replaceChildren(el("option", { value: "-1" }, "全部類別"),
      ...S.data.names.map((n, c) => el("option", { value: String(c) }, `${n}（${ZH[n] || ""}）`)));
    a.value = S.A; b.value = S.B; cs.value = String(S.cls);
  }

  function bindControls() {
    $("evA").addEventListener("change", (e) => { S.A = e.target.value; if (S.B === S.A) { S.B = ""; $("evB").value = ""; } renderAll(true); });
    $("evB").addEventListener("change", (e) => { S.B = e.target.value === S.A ? "" : e.target.value; e.target.value = S.B; renderAll(true); });
    $("evCls").addEventListener("change", (e) => setClass(Number(e.target.value)));
    const conf = $("evConf"), out = $("evConfOut");
    let t = null;
    conf.addEventListener("input", () => {
      S.conf = Number(conf.value) / 100;
      out.textContent = S.conf.toFixed(2);
      clearTimeout(t); t = setTimeout(renderGrid, 120);
    });
    $("evFilter").addEventListener("click", (e) => {
      const btn = e.target.closest("button"); if (!btn || btn.disabled) return;
      S.filter = btn.dataset.v;
      $("evFilter").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === btn)));
      renderGrid();
    });
    $("evApToggle").addEventListener("click", (e) => {
      S.table = !S.table;
      e.target.setAttribute("aria-pressed", String(S.table));
      e.target.textContent = S.table ? "圖表" : "表格";
      renderAp();
    });
    let rt = null;
    addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (!$("tab-eval").hidden) { renderAp(); renderPr(); } }, 150); });
  }

  function renderAll(modelsChanged) {
    const diffBtn = $("evFilter").querySelector('[data-v="diff"]');
    diffBtn.disabled = !S.B;
    if (!S.B && S.filter === "diff") { S.filter = "all"; $("evFilter").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.v === "all"))); }
    renderKeys();
    renderKpis();
    renderAp();
    renderPr();
    renderGrid();
    if (modelsChanged !== false) requestBoot();
  }

  async function start() {
    renderKpis();
    try {
      const res = await fetch(DATA_URL);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      S.data = Metrics.toXYXY(await res.json());
    } catch (e) {
      $("evKpis").replaceChildren(el("p", { class: "err" }, `測試集資料載入失敗：${e.message || e}`));
      return;
    }
    fillSelects();
    renderAll(true);
  }

  window.EvalView = {
    show() {
      if (!S.started) {
        S.started = true;
        bindControls();
        bindDialog();
        start();
      } else if (S.data) {
        renderAp(); renderPr();                        // 分頁隱藏時量不到寬度，切回來重畫
      }
    },
    _state: S,
  };
})();
