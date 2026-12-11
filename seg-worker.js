// Scene segmentation worker: labels every part of a camera frame (floor, sidewalk, road, wall,
// door, pole, stairs...) with SegFormer-B0 trained on ADE20K, so the main page can find where
// walkable ground ends. Runs off the main thread so the camera view stays smooth.
'use strict';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
importScripts(ORT + 'ort.wasm.min.js');
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = 1; // GitHub Pages can't enable the cross-origin isolation threads need

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let session = null;

onmessage = async e => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      session = await ort.InferenceSession.create(msg.url, { executionProviders: ['wasm'] });
      postMessage({ type: 'ready' });
    } else if (msg.type === 'run') {
      const t0 = performance.now();
      const { data, width: W, height: H } = msg; // RGBA pixels
      const n = W * H, x = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        x[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
        x[n + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
        x[2 * n + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
      }
      const out = await session.run({ pixel_values: new ort.Tensor('float32', x, [1, 3, H, W]) });
      const lg = out.logits, [, C, h, w] = lg.dims, L = lg.data, hw = h * w;
      const mask = new Uint8Array(hw);
      for (let p = 0; p < hw; p++) {
        let best = -Infinity, bi = 0;
        for (let c = 0; c < C; c++) { const v = L[c * hw + p]; if (v > best) { best = v; bi = c; } }
        mask[p] = bi;
      }
      postMessage({ type: 'mask', mask, w, h, ms: Math.round(performance.now() - t0) }, [mask.buffer]);
    }
  } catch (err) {
    postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
