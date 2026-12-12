// Scene segmentation worker: labels every part of a camera frame (floor, sidewalk, road, wall,
// door, pole, stairs...) with SegFormer-B0 trained on ADE20K, so the main page can find where
// walkable ground ends. Runs off the main thread so the camera view stays smooth.
//
// Speed: it first tries the phone's graphics chip through WebGPU (several times faster), using the
// half-precision model when the GPU supports it (8 MB) or the full one (15 MB). If WebGPU is missing
// or fails its test run, it falls back to the processor (CPU) with the small compressed model (4 MB).
'use strict';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let session = null, backend = 'CPU';

function toTensor(data, W, H) {
  const n = W * H, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    x[n + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    x[2 * n + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return new ort.Tensor('float32', x, [1, 3, H, W]);
}

async function tryGpu(urls) {
  if (!self.navigator || !navigator.gpu) return false;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return false;
  importScripts(ORT + 'ort.webgpu.min.js'); // also contains the CPU backend, for the fallback
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  ort.env.webgpu.adapter = adapter;
  ort.env.logLevel = 'error';
  // Half precision first if the GPU supports it, then full precision.
  const tries = adapter.features.has('shader-f16') ? [['GPU', urls.fp16], ['GPU32', urls.fp32]] : [['GPU32', urls.fp32]];
  for (const [name, url] of tries) {
    try {
      session = await ort.InferenceSession.create(url, { executionProviders: ['webgpu'] });
      // Test run: must give sensible numbers, otherwise don't trust this GPU.
      const out = await session.run({ pixel_values: toTensor(new Uint8ClampedArray(192 * 256 * 4).fill(128), 192, 256) });
      const d = out.logits.data;
      for (let i = 0; i < d.length; i += 997) if (!Number.isFinite(d[i])) throw new Error('GPU test run gave invalid numbers');
      backend = name;
      return true;
    } catch (e) {
      session = null;
      postMessage({ type: 'note', message: `WebGPU (${name}) failed: ` + (e && e.message || e) });
    }
  }
  return false;
}

async function useCpu(urls) {
  if (!self.ort) {
    importScripts(ORT + 'ort.wasm.min.js');
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = 1; // GitHub Pages can't enable the cross-origin isolation threads need
  }
  session = await ort.InferenceSession.create(urls.cpu, { executionProviders: ['wasm'] });
  backend = 'CPU';
}
let URLS = null;

async function init(urls, allowGpu) {
  URLS = urls;
  let gpu = false;
  if (allowGpu) { try { gpu = await tryGpu(urls); } catch (e) { gpu = false; } }
  if (!gpu) await useCpu(urls);
  postMessage({ type: 'ready', backend });
}

onmessage = async e => {
  const msg = e.data;
  try {
    if (msg.type === 'init') await init(msg.urls, msg.gpu !== false);
    else if (msg.type === 'run') {
      const t0 = performance.now();
      const out = await session.run({ pixel_values: toTensor(msg.data, msg.width, msg.height) });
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
    // The GPU failed during use (driver problem, memory, page in background...): carry on with the processor.
    if (backend.startsWith('GPU') && URLS) {
      postMessage({ type: 'note', message: 'GPU run failed, switching to the processor: ' + (err && err.message || err) });
      try { await useCpu(URLS); postMessage({ type: 'ready', backend }); } catch (e2) { postMessage({ type: 'error', message: String(e2 && e2.message || e2) }); }
      postMessage({ type: 'error', message: 'switched' }); // lets the page ask for the next frame
      return;
    }
    postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
