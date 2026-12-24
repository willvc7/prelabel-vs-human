/* Detection metrics shared by the page and the bootstrap worker.
 *
 * Mirrors YOLOv7 test.py / utils/metrics.py (and analysis/eval_bootstrap.py):
 *  - per image and per ground-truth class, predictions (highest confidence
 *    first) take their best-IoU target; a target is matched at most once;
 *  - AP per class from the precision envelope with 101-point interpolation;
 *  - mAP = mean over the classes present in the ground truth.
 * Bootstrap resamples images with replacement; a resample is expressed as
 * per-image weights (how many times each image was drawn), so no re-sorting
 * is needed per resample.
 */
(function (root) {
  "use strict";

  const IOUV = Array.from({ length: 10 }, (_, i) => 0.5 + i * (0.45 / 9));   // numpy.linspace(0.5, 0.95, 10)
  const NT = IOUV.length;

  /* data.json keeps the original normalized xywh (as in the YOLO txt files);
   * convert once with the same arithmetic as eval_bootstrap.xywh2xyxy. */
  function toXYXY(data) {
    if (data._xyxy) return data;
    const cv = (b, o) => {
      const x = b[o], y = b[o + 1], w = b[o + 2], h = b[o + 3];
      b[o] = x - w / 2; b[o + 1] = y - h / 2; b[o + 2] = x + w / 2; b[o + 3] = y + h / 2;
    };
    data.images.forEach((im) => im.gt.forEach((g) => cv(g, 1)));
    Object.values(data.runs).forEach((r) => r.preds.forEach((ps) => ps.forEach((p) => cv(p, 2))));
    data._xyxy = true;
    return data;
  }

  function iou(a, b) {          // a, b: [x1, y1, x2, y2]
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const inter = w * h;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-16);
  }

  /* gt: [[cls, x1, y1, x2, y2]], preds: [[cls, conf, x1, y1, x2, y2]] sorted by conf desc.
   * Returns Uint8Array(preds.length * NT): correct flag per IoU threshold. */
  function matchImage(gt, preds) {
    const correct = new Uint8Array(preds.length * NT);
    const classes = [...new Set(gt.map((g) => g[0]))];
    for (const c of classes) {
      const ti = [];
      gt.forEach((g, i) => { if (g[0] === c) ti.push(i); });
      const pi = [];
      preds.forEach((p, i) => { if (p[0] === c) pi.push(i); });
      if (!pi.length) continue;
      const detected = new Set();
      for (const j of pi) {
        const pb = preds[j].slice(2);
        let best = -1, bi = 0;
        for (const t of ti) {
          const v = iou(pb, gt[t].slice(1));
          if (v > best) { best = v; bi = t; }
        }
        if (!(best > IOUV[0]) || detected.has(bi)) continue;
        detected.add(bi);
        for (let k = 0; k < NT; k++) correct[j * NT + k] = best > IOUV[k] ? 1 : 0;
        if (detected.size === ti.length) break;
      }
    }
    return correct;
  }

  /* Flatten one run: predictions of all images, sorted by confidence (desc),
   * grouped by class, plus label counts per image and class. */
  function prepareRun(data, runKey) {
    const nc = data.names.length;
    const imgs = data.images;
    const preds = data.runs[runKey].preds;
    const all = [];
    const gtCount = new Float64Array(imgs.length * nc);
    imgs.forEach((im, i) => {
      im.gt.forEach((g) => { gtCount[i * nc + g[0]]++; });
      const p = preds[i];
      const corr = matchImage(im.gt, p);
      p.forEach((row, j) => all.push({ img: i, cls: row[0], conf: row[1], c: corr.subarray(j * NT, j * NT + NT) }));
    });
    all.sort((a, b) => b.conf - a.conf);              // stable: ties keep image order
    const byClass = Array.from({ length: nc }, () => []);
    all.forEach((p) => byClass[p.cls].push(p));
    const packed = byClass.map((list) => {
      const img = new Int32Array(list.length);
      const corr = new Uint8Array(list.length * NT);
      const conf = new Float64Array(list.length);
      list.forEach((p, i) => { img[i] = p.img; conf[i] = p.conf; corr.set(p.c, i * NT); });
      return { img, corr, conf, n: list.length };
    });
    return { nc, nImg: imgs.length, gtCount, byClass: packed };
  }

  /* numpy.interp(x, xp, fp) for non-decreasing xp (duplicates allowed). */
  function interp(x, xp, fp, n) {
    if (x < xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    // 與 numpy 相同：取最大的 j 使 xp[j] <= x（xp 有重複值時取最後一個，例如開頭幾個誤判讓 recall 停在 0）
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xp[mid] <= x) lo = mid; else hi = mid;
    }
    const j = lo;
    return fp[j] + (fp[j + 1] - fp[j]) * (x - xp[j]) / (xp[j + 1] - xp[j]);
  }

  // scratch buffers reused across calls
  let bufR = new Float64Array(16), bufP = new Float64Array(16);
  function ensure(n) {
    if (bufR.length < n) { bufR = new Float64Array(n * 2); bufP = new Float64Array(n * 2); }
  }

  /* compute_ap on the first m points already in bufR/bufP (recall, precision). */
  function computeAp(m) {
    // shift to make room for the sentinels: mrec = [0, r..., r_last + 0.01], mpre = [1, p..., 0]
    for (let i = m; i > 0; i--) { bufR[i] = bufR[i - 1]; bufP[i] = bufP[i - 1]; }
    bufR[0] = 0; bufP[0] = 1;
    bufR[m + 1] = bufR[m] + 0.01; bufP[m + 1] = 0;
    const n = m + 2;
    for (let i = n - 2; i >= 0; i--) if (bufP[i] < bufP[i + 1]) bufP[i] = bufP[i + 1];
    let ap = 0, prev = interp(0, bufR, bufP, n);
    for (let k = 1; k <= 100; k++) {
      const y = interp(k / 100, bufR, bufP, n);
      ap += (prev + y) * 0.005;                        // trapz with dx = 0.01
      prev = y;
    }
    return ap;
  }

  /* AP[class][threshold] for one run. weights: per-image multiplicity, or null (= all 1).
   * Returns { ap: Float64Array(nc*NT), present: Uint8Array(nc) }. */
  function apPerClass(prep, weights) {
    const { nc, nImg, gtCount, byClass } = prep;
    const ap = new Float64Array(nc * NT);
    const present = new Uint8Array(nc);
    for (let c = 0; c < nc; c++) {
      let nl = 0;
      for (let i = 0; i < nImg; i++) nl += (weights ? weights[i] : 1) * gtCount[i * nc + c];
      if (nl <= 0) continue;
      present[c] = 1;
      const P = byClass[c];
      if (!P.n) continue;
      ensure(P.n + 2);
      for (let k = 0; k < NT; k++) {
        let tp = 0, fp = 0, m = 0;
        for (let i = 0; i < P.n; i++) {
          const w = weights ? weights[P.img[i]] : 1;
          if (!w) continue;
          if (P.corr[i * NT + k]) tp += w; else fp += w;
          bufR[m] = tp / (nl + 1e-16);
          bufP[m] = tp / (tp + fp);
          m++;
        }
        if (m) ap[c * NT + k] = computeAp(m);
      }
    }
    return { ap, present };
  }

  function summarize(prep, weights) {
    const { ap, present } = apPerClass(prep, weights);
    const nc = prep.nc;
    const perClass = new Float64Array(nc).fill(NaN);
    const perClass50 = new Float64Array(nc).fill(NaN);
    let s = 0, s50 = 0, n = 0;
    for (let c = 0; c < nc; c++) {
      if (!present[c]) continue;
      let v = 0;
      for (let k = 0; k < NT; k++) v += ap[c * NT + k];
      perClass[c] = v / NT;
      perClass50[c] = ap[c * NT];
      s += perClass[c]; s50 += perClass50[c]; n++;
    }
    return { map: n ? s / n : NaN, map50: n ? s50 / n : NaN, perClass, perClass50 };
  }

  /* Precision envelope at IoU 0.5 for plotting: points [recall, precision]. */
  function prCurve(prep, c) {
    const { nc, nImg, gtCount, byClass } = prep;
    let nl = 0;
    for (let i = 0; i < nImg; i++) nl += gtCount[i * nc + c];
    const P = byClass[c];
    if (!nl || !P.n) return [];
    const rec = [0], prec = [1];
    let tp = 0, fp = 0;
    for (let i = 0; i < P.n; i++) {
      if (P.corr[i * NT]) tp++; else fp++;
      rec.push(tp / nl); prec.push(tp / (tp + fp));
    }
    for (let i = prec.length - 2; i >= 0; i--) if (prec[i] < prec[i + 1]) prec[i] = prec[i + 1];
    return rec.map((r, i) => [r, prec[i]]);
  }

  /* numpy.percentile (linear) on a copy. */
  function percentile(values, q) {
    const v = values.filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
    if (!v.length) return NaN;
    const pos = (v.length - 1) * q / 100;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
  }

  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Paired bootstrap over images. Returns CI for mAP, per-class AP and (if B given) the difference. */
  function bootstrap(prepA, prepB, nBoot, seed, onProgress) {
    const rnd = mulberry32(seed);
    const n = prepA.nImg, nc = prepA.nc;
    const w = new Float64Array(n);
    const mA = [], mB = [], d = [];
    const cA = Array.from({ length: nc }, () => []);
    const cB = Array.from({ length: nc }, () => []);
    const cD = Array.from({ length: nc }, () => []);
    for (let b = 0; b < nBoot; b++) {
      w.fill(0);
      for (let i = 0; i < n; i++) w[Math.floor(rnd() * n)]++;
      const a = summarize(prepA, w);
      mA.push(a.map);
      for (let c = 0; c < nc; c++) cA[c].push(a.perClass[c]);
      if (prepB) {
        const r = summarize(prepB, w);
        mB.push(r.map); d.push(a.map - r.map);
        for (let c = 0; c < nc; c++) { cB[c].push(r.perClass[c]); cD[c].push(a.perClass[c] - r.perClass[c]); }
      }
      if (onProgress && (b % 25 === 24 || b === nBoot - 1)) onProgress((b + 1) / nBoot);
    }
    const ci = (arr) => [percentile(arr, 2.5), percentile(arr, 97.5)];
    return {
      nBoot,
      mapA: ci(mA),
      mapB: prepB ? ci(mB) : null,
      diff: prepB ? ci(d) : null,
      perClassA: cA.map(ci),
      perClassB: prepB ? cB.map(ci) : null,
      perClassDiff: prepB ? cD.map(ci) : null,
    };
  }

  /* Per-image review at one confidence threshold and IoU 0.5 (same greedy rule).
   * Returns { tp: [pred], fp: [pred], fn: [gt] }. */
  function reviewImage(gt, preds, confThres, cls) {
    const P = preds.filter((p) => p[1] >= confThres && (cls < 0 || p[0] === cls));
    const G = gt.filter((g) => cls < 0 || g[0] === cls);
    const matchedGt = new Set();
    const tp = [], fp = [];
    for (const p of P) {
      let best = -1, bi = -1;
      G.forEach((g, i) => {
        if (g[0] !== p[0]) return;
        const v = iou(p.slice(2), g.slice(1));
        if (v > best) { best = v; bi = i; }
      });
      if (best > 0.5 && !matchedGt.has(bi)) { matchedGt.add(bi); tp.push(p); } else fp.push(p);
    }
    const fn = G.filter((_, i) => !matchedGt.has(i));
    return { tp, fp, fn };
  }

  root.Metrics = { IOUV, toXYXY, iou, matchImage, prepareRun, summarize, prCurve, bootstrap, reviewImage, percentile };
})(typeof self !== "undefined" ? self : this);
