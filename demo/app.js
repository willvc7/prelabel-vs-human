/* Browser demo for the v10 wildlife YOLOv7 models (ONNX Runtime Web).
 * 即時偵測：E2v3 推論、與 E0 滑動對照、各尺度偵測熱力圖。 */
(() => {
  "use strict";

  // ---- 設定 ---------------------------------------------------------------
  // 模型放在 Hugging Face（支援 CORS）；本機開發時讀 demo/model/。
  // GitHub Releases 的下載網址不允許瀏覽器跨網域讀取，不能用。
  // 上傳後把 HF_REPO 填成「使用者名稱/repo 名稱」。?model=<網址> 可暫時替換主模型。
  const HF_REPO = "";
  const isLocal = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  const MODEL_BASE = HF_REPO && !isLocal ? `https://huggingface.co/${HF_REPO}/resolve/main/` : "model/";
  const MODELS = {
    E2v3: { url: MODEL_BASE + "wildlife_E2v3_s0_640_web.onnx", name: "E2v3", sub: "人工修正＋COCO 擴增" },
    E0: { url: MODEL_BASE + "wildlife_E0_s0_640_web.onnx", name: "E0", sub: "僅 COCO 自動標註" },
  };
  const INPUT = 640;                                                        // 與訓練、正式評估相同
  const LEVELS = [8, 16, 32].map((s) => ({ stride: s, n: INPUT / s }));   // P3 / P4 / P5
  const NA = 3;                                                             // anchors per cell
  const CACHE_NAME = "prelabel-vs-human-model-v1";
  const CLASSES = [
    { en: "buffalo", zh: "水牛", color: "#b45309" },
    { en: "elephant", zh: "大象", color: "#475569" },
    { en: "rhino", zh: "犀牛", color: "#0f766e" },
    { en: "zebra", zh: "斑馬", color: "#1d4ed8" },
    { en: "person", zh: "人", color: "#be123c" },
    { en: "bird", zh: "鳥", color: "#ca8a04" },
    { en: "vehicle", zh: "車", color: "#15803d" },
  ];
  const NC = CLASSES.length;
  const N_ANIMALS = 4;          // 前四類是動物，彼此互斥（同一隻只能是一種）
  // 熱力圖：單一色相（藍）的連續色階，深色底上由暗到亮
  const HEAT_RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];

  const param = new URLSearchParams(location.search).get("model");
  if (param) MODELS.E2v3.url = param;

  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const badge = $("badge");
  const stageMsg = $("stageMsg"), stageInfo = $("stageInfo");
  const confEl = $("conf"), iouEl = $("iou");
  const confOut = $("confOut"), iouOut = $("iouOut");
  const fileEl = $("file"), dropEl = $("drop");
  const samplesEl = $("samples"), legendEl = $("legend");
  const viewEl = $("view"), levelEl = $("level"), heatOpts = $("heatOpts");
  const compareEl = $("compare");

  const sessions = {};          // name -> { s, backend }
  const loading = {};           // name -> Promise
  let busy = false;
  let pending = null;           // 推論進行中又選了新圖：只保留最後一張
  let last = null;              // { img, meta, outs: { name: {data, total, stride, ms} } }
  let layers = null;            // 已畫好的各模型圖層（換門檻／檢視時重畫，拖分隔線時沿用）
  let divider = 0.5;            // 對照分隔線位置（0–1，圖片寬度比例）
  let objectUrl = null;
  const state = { view: "boxes", level: -1, compare: false };

  // ---- UI 小工具 ------------------------------------------------------------
  function setBadge(text, kind = "") {
    badge.textContent = text;
    badge.className = "badge" + (kind ? " " + kind : "");
  }

  function readyBadge() {
    const m = sessions.E2v3;
    if (m) setBadge(`就緒 · ${m.backend}`, "ok");
  }

  function renderLegend() {
    legendEl.innerHTML = "";
    for (const c of CLASSES) {
      const li = document.createElement("li");
      li.innerHTML = `<span class="swatch" style="background:${c.color}"></span>` +
        `<span class="name">${c.zh} <span class="en">${c.en}</span></span>` +
        `<span class="count e0" hidden>0</span><span class="count main">0</span>`;
      legendEl.appendChild(li);
    }
  }

  function setCounts(byModel) {
    legendEl.classList.toggle("comparing", state.compare);
    const rows = legendEl.querySelectorAll("li");
    const counts = {};
    for (const [name, dets] of Object.entries(byModel)) {
      counts[name] = new Array(NC).fill(0);
      dets.forEach((d) => counts[name][d.cls]++);
    }
    rows.forEach((li, i) => {
      const main = li.querySelector(".main"), e0 = li.querySelector(".e0");
      const vm = counts.E2v3 ? counts.E2v3[i] : 0;
      main.textContent = vm; main.classList.toggle("hit", vm > 0);
      e0.hidden = !state.compare;
      const ve = counts.E0 ? counts.E0[i] : 0;
      e0.textContent = ve; e0.classList.toggle("hit", ve > 0);
      li.classList.toggle("found", vm > 0 || (state.compare && ve > 0));
    });
  }

  // 圖像框依圖片比例縮放（styles.css 的 .stage 用 --ar 算寬高），不預留多餘空間
  function sizeCanvas(w, h) {
    canvas.width = w; canvas.height = h;
    canvas.closest(".stage").style.setProperty("--ar", (w / h).toFixed(4));
    canvas.hidden = false;
    stageMsg.hidden = true;
  }

  function placeholder(text, isErr = false) {
    layers = null;
    canvas.hidden = true;
    canvas.closest(".stage").style.removeProperty("--ar");
    stageMsg.hidden = false;
    stageMsg.classList.toggle("isErr", isErr);
    stageMsg.querySelector("p").textContent = text;
    stageInfo.textContent = "";
  }

  function showError(text) { placeholder(text, true); }

  // ---- 模型下載（含進度與快取） ----------------------------------------------
  async function fetchModel(url, label) {
    let cache = null;
    try { cache = await caches.open(CACHE_NAME); } catch { /* 非 https 或隱私模式 */ }
    // 成功取得後，清掉快取裡已不使用的舊模型
    const keep = new Set(Object.values(MODELS).map((m) => new URL(m.url, location.href).href));
    const prune = async () => {
      for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
    };
    if (cache) {
      const hit = await cache.match(url);
      if (hit) {
        setBadge(`${label} 從快取載入`);
        const bytes = new Uint8Array(await hit.arrayBuffer());
        prune().catch(() => {});
        return bytes;
      }
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    let bytes;
    if (res.body && total) {
      const reader = res.body.getReader();
      bytes = new Uint8Array(total);
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (got + value.length > bytes.length) {          // content-length 不準時擴充
          const bigger = new Uint8Array(Math.max(bytes.length * 2, got + value.length));
          bigger.set(bytes); bytes = bigger;
        }
        bytes.set(value, got);
        got += value.length;
        setBadge(`${label} 下載中 ${Math.round(Math.min(1, got / total) * 100)}%`);
      }
      bytes = bytes.subarray(0, got);
    } else {
      setBadge(`${label} 下載中`);
      bytes = new Uint8Array(await res.arrayBuffer());
    }
    if (cache) {
      cache.put(url, new Response(bytes.slice(), { headers: { "content-type": "application/octet-stream" } }))
        .then(prune).catch(() => {});
    }
    return bytes;
  }

  const zeroInput = () => new ort.Tensor("float32", new Float32Array(3 * INPUT * INPUT), [1, 3, INPUT, INPUT]);

  async function createSession(bytes) {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
    const opts = { graphOptimizationLevel: "all" };
    const forced = new URLSearchParams(location.search).get("ep");   // ?ep=wasm 可強制使用 WASM

    if (navigator.gpu && forced !== "wasm") {
      let s = null;
      try {
        s = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["webgpu"] });
        // 暖機兼健檢：即使輸入全 0，正常模型的框座標也會因網格偏移而非 0。
        // 某些運算子在部分 GPU／驅動上會靜默輸出全 0，這時改用 WASM。
        const o = await s.run({ [s.inputNames[0]]: zeroInput() });
        const data = o[s.outputNames[0]].data;
        if (!data.some((v) => v !== 0) || data.some(Number.isNaN)) throw new Error("WebGPU 輸出異常");
        return { s, backend: "WebGPU" };
      } catch (e) {
        console.warn("WebGPU 無法使用，改用 WASM：", e);
        if (s) s.release().catch(() => {});
      }
    }
    // 多執行緒需要 cross-origin isolation；GitHub Pages 預設沒有，就用單執行緒並放到 worker 執行。
    const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.proxy = true;
    const s = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["wasm"] });
    await s.run({ [s.inputNames[0]]: zeroInput() });   // 暖機
    return { s, backend: threads > 1 ? `WASM ×${threads}` : "WASM" };
  }

  function loadModel(name) {
    if (!loading[name]) {
      loading[name] = (async () => {
        const bytes = await fetchModel(MODELS[name].url, name);
        setBadge(`${name} 準備推論環境`);
        sessions[name] = await createSession(bytes);
        return sessions[name];
      })();
      loading[name].catch(() => { delete loading[name]; });
    }
    return loading[name];
  }

  // ---- 前處理 ----------------------------------------------------------------
  const prepCanvas = document.createElement("canvas");
  prepCanvas.width = INPUT; prepCanvas.height = INPUT;
  const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

  function preprocess(img) {
    const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
    const scale = Math.min(INPUT / iw, INPUT / ih);
    const w = Math.round(iw * scale), h = Math.round(ih * scale);
    const padX = Math.floor((INPUT - w) / 2), padY = Math.floor((INPUT - h) / 2);
    prepCtx.fillStyle = "rgb(114,114,114)";
    prepCtx.fillRect(0, 0, INPUT, INPUT);
    prepCtx.drawImage(img, padX, padY, w, h);
    const rgba = prepCtx.getImageData(0, 0, INPUT, INPUT).data;
    const n = INPUT * INPUT;
    // 每次新配置：WASM proxy 模式會把 buffer 轉移給 worker，重用會拿到已分離的陣列
    const buf = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      buf[i] = rgba[j] / 255;
      buf[n + i] = rgba[j + 1] / 255;
      buf[2 * n + i] = rgba[j + 2] / 255;
    }
    return { buf, meta: { scale, padX, padY, iw, ih } };
  }

  // ---- 後處理 ----------------------------------------------------------------
  const iou = (a, b) => {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
  };

  // 四類動物合在一起做 NMS：同一隻不會同時標成水牛和大象，只留分數最高的類別。
  // 人、鳥、車仍各自處理，避免騎在或站在動物身上的人、鳥被動物框吃掉。
  function nms(dets, thres) {
    const out = [];
    const groups = Array.from({ length: NC }, () => []);
    dets.forEach((d) => groups[d.cls < N_ANIMALS ? 0 : d.cls].push(d));
    for (const list of groups) {
      list.sort((a, b) => b.score - a.score);
      const removed = new Uint8Array(list.length);
      for (let i = 0; i < list.length; i++) {
        if (removed[i]) continue;
        out.push(list[i]);
        for (let j = i + 1; j < list.length; j++) {
          if (!removed[j] && iou(list[i], list[j]) > thres) removed[j] = 1;
        }
      }
    }
    return out.sort((a, b) => b.score - a.score);
  }

  // 輸出 [1, N, 5+NC]：cx, cy, w, h, obj, cls…（輸入影像座標）。換回原圖座標並裁切到邊界內。
  function decode(out, meta, confThres) {
    const { data, total, stride } = out;
    const dets = [];
    for (let i = 0; i < total; i++) {
      const o = i * stride;
      const obj = data[o + 4];
      if (obj < confThres) continue;                  // score = obj × cls ≤ obj，可先排除
      let best = 0, cls = -1;
      for (let c = 0; c < NC; c++) {
        const s = data[o + 5 + c];
        if (s > best) { best = s; cls = c; }
      }
      const score = obj * best;
      if (score < confThres || cls < 0) continue;
      const cx = (data[o] - meta.padX) / meta.scale;
      const cy = (data[o + 1] - meta.padY) / meta.scale;
      const w = data[o + 2] / meta.scale, h = data[o + 3] / meta.scale;
      const x1 = Math.max(0, cx - w / 2), y1 = Math.max(0, cy - h / 2);
      const x2 = Math.min(meta.iw, cx + w / 2), y2 = Math.min(meta.ih, cy + h / 2);
      if (x2 - x1 < 1 || y2 - y1 < 1) continue;
      dets.push({ x1, y1, x2, y2, score, cls });
    }
    return dets;
  }

  // 每個網格位置的最高分數（obj × 最佳類別分數，取 3 個 anchor 的最大值）
  function heatGrid(out, level) {
    const { data, stride } = out;
    let off = 0;
    for (let l = 0; l < level; l++) off += NA * LEVELS[l].n * LEVELS[l].n;
    const n = LEVELS[level].n;
    const g = new Float32Array(n * n);
    for (let a = 0; a < NA; a++) {
      for (let k = 0; k < n * n; k++) {
        const o = (off + a * n * n + k) * stride;
        let best = 0;
        for (let c = 0; c < NC; c++) if (data[o + 5 + c] > best) best = data[o + 5 + c];
        const v = data[o + 4] * best;
        if (v > g[k]) g[k] = v;
      }
    }
    return { g, n };
  }

  function heatAll(out) {                              // 三個尺度以雙線性內插放大到 2 倍最細網格後取最大值
    const fine = LEVELS[0].n * 2;
    const g = new Float32Array(fine * fine);
    LEVELS.forEach((L, l) => {
      const h = heatGrid(out, l), n = L.n;
      for (let y = 0; y < fine; y++) {
        const fy = Math.min(n - 1, Math.max(0, ((y + 0.5) * n) / fine - 0.5));
        const y0 = Math.floor(fy), y1 = Math.min(n - 1, y0 + 1), ty = fy - y0;
        for (let x = 0; x < fine; x++) {
          const fx = Math.min(n - 1, Math.max(0, ((x + 0.5) * n) / fine - 0.5));
          const x0 = Math.floor(fx), x1 = Math.min(n - 1, x0 + 1), tx = fx - x0;
          const v = (h.g[y0 * n + x0] * (1 - tx) + h.g[y0 * n + x1] * tx) * (1 - ty) +
                    (h.g[y1 * n + x0] * (1 - tx) + h.g[y1 * n + x1] * tx) * ty;
          if (v > g[y * fine + x]) g[y * fine + x] = v;
        }
      }
    });
    return { g, n: fine };
  }

  const rampRGB = HEAT_RAMP.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  function rampColor(v) {
    const t = Math.min(1, Math.max(0, v)) * (rampRGB.length - 1);
    const i = Math.min(rampRGB.length - 2, Math.floor(t)), f = t - i;
    return rampRGB[i].map((c, k) => Math.round(c + (rampRGB[i + 1][k] - c) * f));
  }

  function heatCanvas({ g, n }) {
    const c = document.createElement("canvas");
    c.width = n; c.height = n;
    const x = c.getContext("2d");
    const im = x.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      const v = g[i];
      const [r, gg, b] = rampColor(v);
      im.data[i * 4] = r; im.data[i * 4 + 1] = gg; im.data[i * 4 + 2] = b;
      im.data[i * 4 + 3] = Math.round(Math.min(0.9, Math.pow(v, 0.6)) * 255);
    }
    x.putImageData(im, 0, 0);
    return c;
  }

  // ---- 繪圖 ------------------------------------------------------------------
  function drawBoxes(g, dets, iw, ih) {
    const m = Math.min(iw, ih);
    const line = Math.max(2, Math.round(m / 300));
    const font = Math.max(13, Math.round(m / 36));
    g.lineWidth = line;
    g.font = `700 ${font}px "Noto Sans TC", "Microsoft JhengHei", sans-serif`;
    g.textBaseline = "top";
    for (const d of [...dets].reverse()) {           // 高分最後畫，標籤在最上層
      const c = CLASSES[d.cls];
      g.strokeStyle = c.color;
      g.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
      const label = `${c.en} ${d.score.toFixed(2)}`;
      const tw = g.measureText(label).width + 10, th = font + 6;
      const lx = Math.min(d.x1, iw - tw);
      const ly = d.y1 - th >= 0 ? d.y1 - th : d.y1;   // 頂端放不下就放框內
      g.fillStyle = c.color;
      g.fillRect(lx, ly, tw, th);
      g.fillStyle = "#fff";
      g.fillText(label, lx + 5, ly + 3);
    }
  }

  function buildLayer(name) {
    const { img, meta } = last;
    const out = last.outs[name];
    const iw = meta.iw, ih = meta.ih;
    const c = document.createElement("canvas");
    c.width = iw; c.height = ih;
    const g = c.getContext("2d");
    g.drawImage(img, 0, 0);
    const conf = Number(confEl.value) / 100, iouT = Number(iouEl.value) / 100;
    const dets = nms(decode(out, meta, conf), iouT);
    if (state.view === "heat") {
      g.fillStyle = "rgba(10,14,12,.55)";            // 壓暗原圖，讓熱力圖看得清楚
      g.fillRect(0, 0, iw, ih);
      const grid = state.level < 0 ? heatAll(out) : heatGrid(out, state.level);
      const h = heatCanvas(grid);
      g.save();
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = "high";
      // 輕微模糊：讓網格邊界柔和（半徑約半個網格）
      const cell = INPUT / grid.n / meta.scale;
      g.filter = `blur(${Math.max(1, cell * 0.45).toFixed(1)}px)`;
      // 網格涵蓋整個 INPUT×INPUT 輸入（含灰邊），換回原圖座標
      g.drawImage(h, -meta.padX / meta.scale, -meta.padY / meta.scale, INPUT / meta.scale, INPUT / meta.scale);
      g.restore();
    } else {
      drawBoxes(g, dets, iw, ih);
    }
    return { canvas: c, dets };
  }

  function chip(g, text, x, y, alignRight, font) {
    g.font = `600 ${font}px "Noto Sans TC", "Microsoft JhengHei", sans-serif`;
    const tw = g.measureText(text).width + font, th = font * 1.7;
    const lx = alignRight ? x - tw : x;
    g.fillStyle = "rgba(15,19,16,.78)";
    g.beginPath();
    g.roundRect(lx, y, tw, th, th / 2);
    g.fill();
    g.fillStyle = "#fff";
    g.textBaseline = "middle";
    g.fillText(text, lx + font / 2, y + th / 2);
  }

  function compose() {
    if (!last || !layers) return;
    const { iw, ih } = last.meta;
    sizeCanvas(iw, ih);
    if (!state.compare || !layers.E0) {
      ctx.drawImage(layers.E2v3.canvas, 0, 0);
      return;
    }
    const x = Math.round(divider * iw);
    ctx.drawImage(layers.E2v3.canvas, 0, 0);
    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, x, ih); ctx.clip();
    ctx.drawImage(layers.E0.canvas, 0, 0);
    ctx.restore();
    // 分隔線與把手
    const m = Math.min(iw, ih);
    const lw = Math.max(2, Math.round(m / 250));
    ctx.fillStyle = "#fff";
    ctx.fillRect(x - lw / 2, 0, lw, ih);
    const r = Math.max(12, Math.round(m / 28));
    ctx.beginPath(); ctx.arc(x, ih / 2, r, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#1f2620"; ctx.lineWidth = Math.max(1.5, r / 8);
    ctx.beginPath();
    ctx.moveTo(x - r * 0.25, ih / 2 - r * 0.35); ctx.lineTo(x - r * 0.55, ih / 2); ctx.lineTo(x - r * 0.25, ih / 2 + r * 0.35);
    ctx.moveTo(x + r * 0.25, ih / 2 - r * 0.35); ctx.lineTo(x + r * 0.55, ih / 2); ctx.lineTo(x + r * 0.25, ih / 2 + r * 0.35);
    ctx.stroke();
    const f = Math.max(12, Math.round(m / 40)), pad = Math.round(f * 0.8);
    chip(ctx, `E0 · ${MODELS.E0.sub}`, pad, pad, false, f);
    chip(ctx, `E2v3 · ${MODELS.E2v3.sub}`, iw - pad, pad, true, f);
  }

  function render() {
    if (!last) return;
    layers = {};
    const counts = {};
    for (const name of Object.keys(last.outs)) {
      if (name === "E0" && !state.compare) continue;
      layers[name] = buildLayer(name);
      counts[name] = layers[name].dets;
    }
    compose();
    setCounts(counts);
    stageInfo.textContent = Object.keys(counts).sort()
      .map((k) => `${k} 偵測到 ${counts[k].length} 個，推論 ${last.outs[k].ms.toFixed(0)} ms`).join("\n");
  }

  function overlay(img, text) {
    const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
    sizeCanvas(iw, ih);
    ctx.drawImage(img, 0, 0);
    const m = Math.min(iw, ih);
    ctx.fillStyle = "rgba(15,19,16,.55)";
    ctx.fillRect(0, 0, iw, ih);
    ctx.fillStyle = "#fff";
    ctx.font = `600 ${Math.max(16, Math.round(m / 22))}px "Noto Sans TC", "Microsoft JhengHei", sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(text, iw / 2, ih / 2);
    ctx.textAlign = "start";
  }

  // ---- 推論 ------------------------------------------------------------------
  async function runModel(name, buf) {
    const { s } = sessions[name];
    const t0 = performance.now();
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", buf, [1, 3, INPUT, INPUT]) });
    const ms = performance.now() - t0;
    const o = out[s.outputNames[0]];
    const res = { data: o.data.slice(), total: o.dims[1], stride: o.dims[2], ms };
    if (o.dispose) o.dispose();
    return res;
  }

  async function predict(img) {
    if (!sessions.E2v3) { pending = img; overlay(img, "模型載入中，完成後自動偵測"); return; }
    if (busy) { pending = img; return; }
    busy = true;
    layers = null;
    overlay(img, "推論中…");
    try {
      const names = ["E2v3"];
      if (state.compare && sessions.E0) names.push("E0");
      const outs = {};
      let meta = null;
      for (const name of names) {
        const p = preprocess(img);                    // 各自一份輸入（proxy 模式會轉移 buffer）
        meta = p.meta;
        outs[name] = await runModel(name, p.buf);
      }
      last = { img, meta, outs };
      render();
    } catch (e) {
      console.error(e);
      showError(`推論失敗：${e.message || e}`);
    } finally {
      busy = false;
      if (pending) { const next = pending; pending = null; predict(next); }
    }
  }

  async function ensureE0Output() {                  // 開啟對照時，若目前圖片還沒有 E0 結果就補跑
    if (!last || last.outs.E0 || !sessions.E0) return;
    const p = preprocess(last.img);
    last.outs.E0 = await runModel("E0", p.buf);
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("無法讀取這張圖片"));
      img.src = src;
    });
  }

  async function useImage(src) {
    try {
      await predict(await loadImage(src));
    } catch (e) {
      showError(e.message);
    }
  }

  function useFile(file) {
    if (!file || !file.type.startsWith("image/")) { showError("請選擇圖片檔"); return; }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    markSample(null);
    useImage(objectUrl);
  }

  function markSample(btn) {
    samplesEl.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
  }

  function addSample(file, label) {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<img src="${file}" alt="${label}"><span>${CLASSES.find((c) => c.en === label).zh}</span>`;
    b.addEventListener("click", () => { markSample(b); useImage(file); });
    samplesEl.appendChild(b);
  }

  // ---- 檢視模式與對照 ---------------------------------------------------------
  function setSegmented(group, value) {
    group.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === value)));
  }

  function bindViewControls() {
    viewEl.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.view = b.dataset.v;
      setSegmented(viewEl, state.view);
      heatOpts.hidden = state.view !== "heat";
      render();
    });
    levelEl.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.level = Number(b.dataset.v);
      setSegmented(levelEl, b.dataset.v);
      render();
    });

    compareEl.addEventListener("change", async () => {
      state.compare = compareEl.checked;
      if (state.compare && !sessions.E0) {
        compareEl.disabled = true;
        try {
          await loadModel("E0");
        } catch (e) {
          console.error(e);
          state.compare = compareEl.checked = false;
          setBadge("E0 載入失敗", "err");
          compareEl.disabled = false;
          return;
        }
        compareEl.disabled = false;
        readyBadge();
      }
      if (state.compare) {
        if (busy) return;                              // 推論中：結束後 pending/下一張會含 E0
        busy = true;
        try { await ensureE0Output(); } finally { busy = false; }
      }
      render();
    });

    // 拖動分隔線（對照模式）：把滑鼠位置換算成 canvas 內的圖片座標（canvas 以 object-fit: contain 顯示）
    const toImageX = (ev) => {
      const r = canvas.getBoundingClientRect();
      const s = Math.min(r.width / canvas.width, r.height / canvas.height);
      const ox = (r.width - canvas.width * s) / 2;
      return (ev.clientX - r.left - ox) / s / canvas.width;
    };
    let dragging = false;
    canvas.addEventListener("pointerdown", (ev) => {
      if (!state.compare || !layers || !layers.E0) return;
      dragging = true;
      canvas.setPointerCapture(ev.pointerId);
      divider = Math.min(1, Math.max(0, toImageX(ev)));
      compose();
    });
    canvas.addEventListener("pointermove", (ev) => {
      canvas.style.cursor = state.compare && layers && layers.E0 ? "ew-resize" : "";
      if (!dragging) return;
      divider = Math.min(1, Math.max(0, toImageX(ev)));
      compose();
    });
    const stop = () => { dragging = false; };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
    canvas.addEventListener("keydown", (ev) => {
      if (!state.compare) return;
      if (ev.key === "ArrowLeft") divider = Math.max(0, divider - 0.05);
      else if (ev.key === "ArrowRight") divider = Math.min(1, divider + 0.05);
      else return;
      ev.preventDefault();
      compose();
    });
  }

  function renderColorbar() {
    const bar = $("colorbar");
    if (bar) bar.style.background = `linear-gradient(90deg, ${HEAT_RAMP.join(",")})`;
  }

  // ---- 分頁 ------------------------------------------------------------------
  function bindTabs() {
    const tabs = document.querySelectorAll('[role="tab"]');
    const show = (id) => {
      tabs.forEach((t) => {
        const on = t.dataset.tab === id;
        t.setAttribute("aria-selected", String(on));
        $(t.getAttribute("aria-controls")).hidden = !on;
      });
      badge.hidden = id !== "live";
      if (id === "eval" && window.EvalView) window.EvalView.show();
      history.replaceState(null, "", id === "eval" ? "#eval" : location.pathname + location.search);
    };
    tabs.forEach((t) => t.addEventListener("click", () => show(t.dataset.tab)));
    if (location.hash === "#eval") show("eval");
  }

  // ---- 設定說明（data-tip）：滑鼠停留或鍵盤聚焦時顯示 ----------------------------
  function bindHelpTips() {
    const tip = $("tooltip");
    let owner = null, timer = 0;
    const hide = () => {
      clearTimeout(timer);
      if (!owner) return;
      owner = null;
      tip.hidden = true;
      tip.classList.remove("help");
    };
    const show = (t) => {
      tip.textContent = t.dataset.tip;
      tip.classList.add("help");
      tip.hidden = false;
      const r = t.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      const y = r.bottom + 8 + h > innerHeight - 8 ? r.top - h - 8 : r.bottom + 8;
      tip.style.left = `${Math.max(8, Math.min(r.left, innerWidth - w - 8))}px`;
      tip.style.top = `${Math.max(8, y)}px`;
    };
    const enter = (t, delay) => {
      if (t === owner) return;
      hide();
      if (!t) return;
      owner = t;
      timer = setTimeout(() => show(t), delay);
    };
    document.addEventListener("pointerover", (e) => { if (e.pointerType !== "touch") enter(e.target.closest("[data-tip]"), 250); });
    document.documentElement.addEventListener("pointerleave", hide);
    document.addEventListener("focusin", (e) => { if (e.target.matches(":focus-visible")) enter(e.target.closest("[data-tip]"), 0); });
    document.addEventListener("focusout", hide);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
    addEventListener("scroll", hide, { passive: true });
    // 讓螢幕報讀器也讀得到說明
    document.querySelectorAll("[data-tip]").forEach((t) => (t.querySelector("input") || t).setAttribute("aria-description", t.dataset.tip));
  }

  // ---- 固定的分頁列 -------------------------------------------------------------
  function bindStickyTabs() {
    const bar = document.querySelector(".topbar"), tabs = bar.querySelector(".tabs");
    const root = document.documentElement;
    const mark = () => bar.classList.toggle("stuck", scrollY > 0 && scrollY >= tabs.offsetTop - 1);
    const measure = () => {
      root.style.setProperty("--tabs-top", `${tabs.offsetTop}px`);
      root.style.setProperty("--tabs-h", `${tabs.offsetHeight}px`);
      mark();
    };
    new ResizeObserver(measure).observe(bar);
    addEventListener("scroll", mark, { passive: true });
    measure();
  }

  // ---- 初始化 ----------------------------------------------------------------
  function bindUI() {
    confEl.addEventListener("input", () => { confOut.textContent = (confEl.value / 100).toFixed(2); render(); });
    iouEl.addEventListener("input", () => { iouOut.textContent = (iouEl.value / 100).toFixed(2); render(); });

    dropEl.addEventListener("click", () => fileEl.click());
    dropEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileEl.click(); }
    });
    fileEl.addEventListener("change", () => { useFile(fileEl.files[0]); fileEl.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => dropEl.addEventListener(ev, (e) => {
      e.preventDefault(); dropEl.classList.add("over");
    }));
    ["dragleave", "drop"].forEach((ev) => dropEl.addEventListener(ev, (e) => {
      e.preventDefault(); dropEl.classList.remove("over");
    }));
    dropEl.addEventListener("drop", (e) => useFile(e.dataTransfer.files[0]));
    window.addEventListener("paste", (e) => {
      if ($("tab-live").hidden) return;
      const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
      if (item) useFile(item.getAsFile());
    });
    bindViewControls();
    bindTabs();
    bindHelpTips();
    bindStickyTabs();
  }

  async function init() {
    renderLegend();
    renderColorbar();
    placeholder("選一張圖片開始");
    addSample("samples/person.jpg?v=2", "person");
    addSample("samples/bird.jpg", "bird");
    addSample("samples/vehicle.jpg", "vehicle");
    bindUI();

    if (location.protocol === "file:") {
      setBadge("無法執行", "err");
      showError("請用本機伺服器開啟（python -m http.server），不能直接雙擊 index.html。");
      return;
    }
    if (!window.ort) {
      setBadge("模型未載入", "err");
      showError("ONNX Runtime Web 載入失敗：請確認可以連到 cdn.jsdelivr.net。");
      return;
    }
    try {
      await loadModel("E2v3");
      readyBadge();
      // 載入期間已選圖就偵測那張，否則先跑第一張範例，讓畫面一開始就有結果
      if (pending) { const img = pending; pending = null; predict(img); }
      else if (!last && !busy) samplesEl.querySelector("button").click();
    } catch (e) {
      console.error(e);
      setBadge("模型未載入", "err");
      showError(`模型載入失敗（${MODELS.E2v3.url}：${e.message || e}）。請依 demo/README.md 放置模型檔。`);
    }
  }

  init();
})();
