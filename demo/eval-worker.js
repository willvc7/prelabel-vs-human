/* Bootstrap confidence intervals off the main thread. */
importScripts("metrics.js?v=12");

let dataPromise = null;
const preps = new Map();

function loadData(url) {
  if (!dataPromise) dataPromise = fetch(url).then((r) => r.json()).then(Metrics.toXYXY);
  return dataPromise;
}

function prep(data, run) {
  if (!preps.has(run)) preps.set(run, Metrics.prepareRun(data, run));
  return preps.get(run);
}

self.onmessage = async (e) => {
  const { id, key, url, runA, runB, nBoot, seed } = e.data;
  try {
    const data = await loadData(url);
    const a = prep(data, runA);
    const b = runB ? prep(data, runB) : null;
    const res = Metrics.bootstrap(a, b, nBoot, seed, (p) => self.postMessage({ id, key, progress: p }));
    self.postMessage({ id, key, result: res });
  } catch (err) {
    self.postMessage({ id, key, error: String(err && err.message || err) });
  }
};
