'use strict';
{
// ---------- Elements ----------
const $ = s => document.querySelector(s);
const video = $('#cam'), overlay = $('#overlay'), octx = overlay.getContext('2d');
const statusEl = $('#status'), logEl = $('#log'), startBtn = $('#start');
const work = document.createElement('canvas');
const wctx = work.getContext('2d', { willReadFrequently: true });

const TESSERACT_URL = 'https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js';

// ---------- State ----------
const S = {
  running: false, busy: false, mode: 'walk', model: null, stream: null, wake: null,
  voice: true, beeps: true, rate: 1.1, busRoute: '',
  objs: [], spoken: {}, pathBlocked: false, clearSince: 0,
  light: { state: null, cand: null, count: 0 },
  zebra: { side: null, cand: null, count: 0 },
  ocrBusy: false, lastOcr: 0, closest: null, nav: null, heading: null,
  height: 170, pitch: 0, scene: null, beep: null,
};

// Settings remembered on this phone
try {
  const saved = JSON.parse(localStorage.getItem('sg-settings') || '{}');
  Object.assign(S, pick(saved, ['voice', 'beeps', 'rate', 'busRoute', 'mode', 'height', 'gpu', 'carry']));
} catch {}
function pick(o, keys) { const r = {}; for (const k of keys) if (k in o) r[k] = o[k]; return r; }
function saveSettings() {
  try { localStorage.setItem('sg-settings', JSON.stringify(pick(S, ['voice', 'beeps', 'rate', 'busRoute', 'mode', 'height', 'gpu', 'carry']))); } catch {}
}

// COCO classes we care about, with spoken names. Others are ignored.
const NAMES = {
  person: 'person', bicycle: 'bike', car: 'car', motorcycle: 'motorbike', bus: 'bus', truck: 'truck',
  'traffic light': 'traffic light', 'fire hydrant': 'fire hydrant', 'stop sign': 'stop sign',
  'parking meter': 'parking meter', bench: 'bench', dog: 'dog', chair: 'chair',
  'potted plant': 'plant pot', suitcase: 'suitcase', umbrella: 'umbrella', skateboard: 'skateboard',
  'dining table': 'table', horse: 'horse',
};
const PLURAL = { person: 'people', bus: 'buses', bench: 'benches' };
const VEHICLES = new Set(['car', 'bus', 'truck', 'motorcycle', 'bicycle']);
const MOVERS = new Set(['person', 'car', 'bus', 'truck', 'motorcycle', 'bicycle', 'dog', 'horse', 'skateboard']);

const R = 6371000, rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
const cap = t => t.charAt(0).toUpperCase() + t.slice(1);

// ---------- Camera geometry ----------
// A phone's main camera sees about 67° across the long side of the picture.
const LONG_TAN = Math.tan(rad(33.5));
// tan of half the field of view: vertical (tv) and horizontal (th)
function cam(W, H) { return H >= W ? { tv: LONG_TAN, th: LONG_TAN * W / H } : { tv: LONG_TAN * H / W, th: LONG_TAN }; }
const camHeight = () => (S.height || 170) / 100 * 0.76; // phone held at chest height
// Distance along the ground to what is seen at picture row y (0 = top, 1 = bottom).
// Uses the phone's tilt sensor when available. Infinity = at or above the horizon.
function groundDist(y, tv) {
  const a = Math.atan((y - 0.5) * 2 * tv) + rad(S.pitch);
  return a <= rad(1.5) ? Infinity : camHeight() / Math.tan(a);
}

// ---------- Scene segmentation: where does walkable ground end? ----------
// The object detector only knows ~80 things (people, cars, benches...). Walls, doors, poles,
// fences, steps and kerbs are invisible to it. So a second model labels every part of the picture,
// and we walk up a corridor as wide as you from your feet until the ground stops being walkable.
const WALK_NAMES = ['floor', 'road', 'grass', 'sidewalk', 'earth', 'rug', 'field', 'sand', 'path', 'runway', 'dirt track', 'land'];
const SPOKEN = {
  wall: 'wall', building: 'wall', house: 'wall', skyscraper: 'wall', hovel: 'wall', tower: 'wall',
  fence: 'fence', railing: 'railing', bannister: 'railing', pole: 'pole', streetlight: 'pole',
  'traffic light': 'pole', signboard: 'sign', column: 'pillar', base: 'post', door: 'door', 'screen door': 'door',
  windowpane: 'glass', mirror: 'glass', stairs: 'steps', stairway: 'steps', step: 'step', escalator: 'escalator',
  car: 'car', van: 'van', bus: 'bus', truck: 'truck', bicycle: 'bike', minibike: 'motorbike', person: 'person',
  tree: 'tree', palm: 'tree', plant: 'plants', flower: 'plants', pot: 'plant pot', ashcan: 'bin', bench: 'bench',
  water: 'water', river: 'water', sea: 'water', lake: 'water', 'swimming pool': 'water', fountain: 'fountain',
  box: 'box', barrel: 'barrel', counter: 'counter', 'kitchen island': 'counter', table: 'table', desk: 'desk',
  'coffee table': 'table', chair: 'chair', 'swivel chair': 'chair', armchair: 'chair', seat: 'seat', stool: 'stool',
  sofa: 'sofa', bed: 'bed', cabinet: 'cabinet', shelf: 'shelf', wardrobe: 'wardrobe', curtain: 'curtain',
  awning: 'awning', booth: 'booth', bag: 'bag', animal: 'animal', rock: 'rock', sculpture: 'statue',
  'arcade machine': 'machine', 'bulletin board': 'board', canopy: 'canopy', tent: 'tent',
};
SPOKEN.road = 'kerb';
const spoken = label => SPOKEN[label] || 'obstacle';
const SEG = { worker: null, ready: false, busy: false, failed: false, labels: [], walk: null, road: -1,
  mask: null, w: 0, h: 0, frameW: 0, frameH: 0, ms: 0 };
const segCanvas = document.createElement('canvas');
// 192x256 is about twice as fast as 256x320 and agrees on ~96% of the walkable-ground map.
segCanvas.width = 192; segCanvas.height = 256;
const sctx = segCanvas.getContext('2d', { willReadFrequently: true });

async function initSeg() {
  if (SEG.worker || SEG.failed) return;
  try {
    const cfg = await (await fetch('models/segformer/config.json')).json();
    SEG.labels = Object.keys(cfg.id2label).sort((a, b) => a - b).map(k => cfg.id2label[k].trim());
    SEG.walk = new Uint8Array(SEG.labels.length);
    for (const n of WALK_NAMES) { const i = SEG.labels.indexOf(n); if (i >= 0) SEG.walk[i] = 1; }
    SEG.road = SEG.labels.indexOf('road'); SEG.tree = SEG.labels.indexOf('tree');
    SEG.paved = new Uint8Array(SEG.labels.length); SEG.soft = new Uint8Array(SEG.labels.length);
    for (const n of ['floor', 'road', 'sidewalk', 'path', 'runway', 'rug']) SEG.paved[SEG.labels.indexOf(n)] = 1;
    for (const n of ['grass', 'earth', 'field', 'sand', 'dirt track', 'land']) SEG.soft[SEG.labels.indexOf(n)] = 1;
    const w = new Worker('seg-worker.js');
    SEG.worker = w;
    w.onmessage = e => {
      const m = e.data;
      if (m.type === 'ready') { SEG.ready = true; SEG.backend = m.backend; show(`Ground analysis running on the ${m.backend.startsWith('GPU') ? 'graphics chip' : 'processor'}.`); }
      else if (m.type === 'note') console.warn(m.message);
      else if (m.type === 'mask') {
        Object.assign(SEG, { busy: false, mask: m.mask, w: m.w, h: m.h, ms: m.ms });
        fixWater();
        learnSelf();
        if (S.running) { guide(); pumpSeg(); } // start the next frame straight away
      } else if (m.type === 'error') {
        console.error('segmentation:', m.message);
        SEG.busy = false;
        if (!SEG.ready) segFailed();
      }
    };
    w.onerror = e => { console.error(e); segFailed(); };
    const url = f => new URL('models/segformer/' + f, location.href).href;
    w.postMessage({ type: 'init', gpu: S.gpu !== false,
      urls: { fp16: url('model_fp16.onnx'), fp32: url('model.onnx'), cpu: url('model_quantized.onnx') } });
  } catch (e) { console.error(e); segFailed(); }
}
// Switch between graphics chip and processor: start the analysis again.
function restartSeg() {
  if (SEG.worker) SEG.worker.terminate();
  Object.assign(SEG, { worker: null, ready: false, busy: false, failed: false, mask: null, backend: '' });
  if (S.running) initSeg();
}
function segFailed() {
  if (SEG.failed) return;
  SEG.failed = true; SEG.ready = false;
  say('Ground analysis could not load, so walls and poles will not be detected. Check your internet connection and restart.', { urgent: true, cooldown: 0 });
}

// Wet tarmac and puddles often look like "water" to the ground analysis. A patch of water that is
// mostly surrounded by pavement or path is a wet patch, not a pond or river: treat it as the
// surface around it, and mention it now and then. Ponds and rivers are edged by grass, trees or banks.
let WATER = null;
function fixWater() {
  const { mask, w, h } = SEG, paved = SEG.paved;
  if (!WATER) { WATER = new Uint8Array(SEG.labels.length); for (const n of ['water', 'sea', 'river', 'lake']) WATER[SEG.labels.indexOf(n)] = 1; }
  const seen = new Uint8Array(w * h);
  let wetAhead = 0;
  for (let s0 = 0; s0 < w * h; s0++) {
    if (seen[s0] || !WATER[mask[s0]]) continue;
    const blob = [s0], edge = new Map(); seen[s0] = 1;
    let pavedEdge = 0, otherEdge = 0;
    for (let k = 0; k < blob.length; k++) {
      const i = blob[k], c = i % w;
      for (const j of [i - w, i + w, c > 0 ? i - 1 : -1, c < w - 1 ? i + 1 : -1]) {
        if (j < 0 || j >= w * h) continue;
        const v = mask[j];
        if (WATER[v]) { if (!seen[j]) { seen[j] = 1; blob.push(j); } continue; }
        if (paved[v]) { pavedEdge++; edge.set(v, (edge.get(v) || 0) + 1); } else otherEdge++;
      }
    }
    if (pavedEdge < 4 || pavedEdge < 0.6 * (pavedEdge + otherEdge)) continue;
    const to = top1(edge);
    for (const i of blob) {
      mask[i] = to;
      const r = (i / w) | 0, c = i % w;
      if (r > h * 0.45 && c > w * 0.3 && c < w * 0.7) wetAhead++;
    }
  }
  if (S.running && wetAhead > w * h * 0.02 && S.mode !== 'bus')
    say('Wet ground or a puddle ahead.', { key: 'wet', cooldown: 60000 });
}

// Something you push or walk with (buggy, wheelchair, walker, guide dog) sits at the bottom of the
// picture and moves with you. With the setting on: if an object-like area has been touching the bottom
// edge almost all the time for the last ~2 seconds, it's yours, and the one there now is ignored.
// (It moves around as you walk, so position isn't used.) Walls, poles, steps and other fixed things are
// never ignored, so they still give warnings.
const CARRY_NAMES = ['person', 'animal', 'car', 'minibike', 'bicycle', 'chair', 'armchair', 'swivel chair', 'seat',
  'box', 'bench', 'ashcan', 'cradle', 'basket', 'bag', 'plaything', 'stool', 'case', 'apparel', 'blanket', 'cushion', 'pillow', 'ottoman', 'sofa', 'tray'];
let CARRY = null, SELF = null, selfScore = 0, selfX = null, selfN = 0;
function learnSelf() {
  const { mask, w, h } = SEG;
  if (!S.carry || !mask) { SELF = null; return; }
  if (!CARRY) { CARRY = new Uint8Array(SEG.labels.length); for (const n of CARRY_NAMES) { const i = SEG.labels.indexOf(n); if (i >= 0) CARRY[i] = 1; } }
  // Object-like areas connected to the bottom edge, within the lower half of the picture.
  const top = Math.floor(h * 0.5), comp = new Int16Array(w * h).fill(-1), comps = [];
  for (let c0 = 0; c0 < w; c0++) {
    const s0 = (h - 1) * w + c0;
    if (comp[s0] >= 0 || !CARRY[mask[s0]]) continue;
    const id = comps.length, cells = [s0]; comp[s0] = id;
    let bx = 0, bn = 0;
    for (let k = 0; k < cells.length; k++) {
      const i = cells[k], r = (i / w) | 0, c = i % w;
      if (r === h - 1) { bx += c; bn++; }
      for (const j of [i - w, i + w, c > 0 ? i - 1 : -1, c < w - 1 ? i + 1 : -1]) {
        if (j < 0 || j >= w * h || comp[j] >= 0 || ((j / w) | 0) < top || !CARRY[mask[j]]) continue;
        comp[j] = id; cells.push(j);
      }
    }
    comps.push({ n: cells.length, x: bx / bn / w });
  }
  const big = comps.filter(o => o.n >= w * h * 0.01);
  const step = Math.max(1, Math.round((SEG.ms || 250) / 250)); // count by time, not frames
  // The one most like what we've been seeing: same side of the picture.
  const near = big.length ? big.reduce((a, b) => (selfX == null ? b.n > a.n : Math.abs(b.x - selfX) < Math.abs(a.x - selfX)) ? b : a) : null;
  if (near && (selfX == null || Math.abs(near.x - selfX) < 0.2)) {
    selfScore = Math.min(30, selfScore + 2 * step);
    selfX = selfX == null ? near.x : selfX * 0.8 + near.x * 0.2;
    // Typical size, learned slowly; a sudden much bigger area means something new has joined it.
    if (near.n < selfN * 3 || selfN === 0) selfN = selfN ? selfN * 0.9 + near.n * 0.1 : near.n;
  } else {
    selfScore = Math.max(0, selfScore - step);
    if (!selfScore) { selfX = null; selfN = 0; }
  }
  if (selfScore < 16) { SELF = null; return; } // about 2 s with it there
  SELF = new Uint8Array(w * h);
  comps.forEach((o, id) => {
    if (Math.abs(o.x - selfX) >= 0.2 || o.n > selfN * 3) return; // different place, or suddenly bigger: not ignored
    for (let i = 0; i < comp.length; i++) if (comp[i] === id) SELF[i] = 1;
  });
}
const isSelf = i => SELF != null && SELF[i] === 1;

function pumpSeg() {
  if (!SEG.ready || SEG.busy || video.readyState < 2) return;
  SEG.busy = true;
  SEG.frameW = video.videoWidth; SEG.frameH = video.videoHeight;
  sctx.drawImage(video, 0, 0, segCanvas.width, segCanvas.height);
  const img = sctx.getImageData(0, 0, segCanvas.width, segCanvas.height);
  SEG.worker.postMessage({ type: 'run', data: img.data, width: segCanvas.width, height: segCanvas.height }, [img.data.buffer]);
}

// ---------- Guidance: turn the scene into simple instructions ----------
// We cast a fan of ~15 straight walking lines across the ground in front of you, each as wide as
// your body, and measure how far each one stays on walkable ground. From that we pick ONE instruction:
//   go     - straight ahead is clear for at least GO_D metres          "Go straight."
//   veer   - straight is blocked, but a slightly different direction is clear  "Bear left." / "Go left."
//   turn   - everything in view is blocked, but a way was seen to the side a moment ago while you
//            swept the phone (compass memory), or the ground carries on off the edge of the picture
//                                                                      "Way open to your left. Turn left slowly."
//   slow   - blocked a few metres ahead, no way round in view          "Wall in 3 metres. Slow down."
//   stop   - blocked within STOP_D metres, no way round in view        "Stop. Wall ahead. Turn slowly to find a way."
// veer/turn also carry "halt" when the obstacle is already very close: "Stop. Wall ahead. Then go left."
const HALF_WIDTH = 0.25; // metres either side of your centre line: 50 cm fits doorways and hallways
// "go" needs GO_D metres of clear ground, "stop" when something is closer than STOP_D.
// Indoors rooms and hallways are only a few metres long; outdoors you walk faster and things move,
// so the distances follow what you are standing on.
const INDOOR = { go: 2.5, stop: 1.4 }, OUTDOOR = { go: 4, stop: 2 };
const OUTDOOR_GROUND = ['sidewalk', 'road', 'grass', 'earth', 'field', 'sand', 'path', 'runway', 'dirt track', 'land'];
let GO_D = INDOOR.go, STOP_D = INDOOR.stop;
const MAX_D = 8, RAYS = 7; // 2*RAYS+1 directions
const G = { key: '', cand: '', count: 0, said: 0, at: 0, dcs: null, rays: null, smooth: [], feet: -1 };
// Short memory of what was seen in each compass direction (5° bins), so openings seen while
// sweeping the phone can be suggested after it points elsewhere. The camera only sees ~40° across.
const MEM = new Array(72).fill(null), MEM_MS = 6000;
const OFFSETS = [-1, -0.5, 0, 0.5, 1].map(f => f * HALF_WIDTH); // across your body width, every ~12 cm

// Ground point (x metres right, z metres ahead) -> position in the picture (0..1), or null if out of view.
function projectF(x, z, g) {
  const den = z * g.cp + g.h * g.sp; // depth along the camera's axis
  if (den <= 0.1) return null;
  const yf = 0.5 + (g.h * g.cp - z * g.sp) / den / (2 * g.tv);
  const xf = 0.5 + x / den / (2 * g.th);
  return yf < 0 || yf >= 1 || xf < 0 || xf >= 1 ? null : [xf, yf];
}
function geom() {
  const { tv, th } = cam(SEG.frameW, SEG.frameH), p = rad(S.pitch);
  return { tv, th, h: camHeight(), cp: Math.cos(p), sp: Math.sin(p), maxT: Math.atan(th) * 0.8 };
}

function castRays() {
  const { mask, w, h, walk } = SEG, g = geom();
  const feetCount = new Map();
  for (let r = h - 4; r < h; r++) for (let c = Math.floor(w * 0.3); c < Math.ceil(w * 0.7); c++) {
    const v = mask[r * w + c]; feetCount.set(v, (feetCount.get(v) || 0) + 1);
  }
  G.feet = top1(feetCount);
  if (G.feet >= 0 && SEG.walk[G.feet]) {
    const lim = OUTDOOR_GROUND.includes(SEG.labels[G.feet]) ? OUTDOOR : INDOOR;
    GO_D = lim.go; STOP_D = lim.stop;
  }
  // Paved surface under you with grass or earth around it = a path through a park: follow the path.
  // (The model often calls park asphalt "road"; with grass around and no cars about, it is a path.)
  let soft = 0, lower = 0, softL = 0, softR = 0, third = 0;
  for (let r = h >> 1; r < h; r++) for (let c = 0; c < w; c++) {
    lower++;
    if (!SEG.soft[mask[r * w + c]]) continue;
    soft++;
    if (c < w / 3) softL++; else if (c >= (2 * w) / 3) softR++;
  }
  third = lower / 3;
  G.softFrac = soft / lower;
  // Grass (or trees) on BOTH sides of the way in many rows, and no cars seen for 10 s: a park path,
  // not a road (a pavement with a grass strip beside a real road keeps its kerb warnings).
  let both = 0, rows = 0;
  for (let r = h >> 1; r < h; r++) {
    let l = false, rt = false; rows++;
    for (let c = 0; c < w; c++) { const v = mask[r * w + c]; if (SEG.soft[v] || v === SEG.tree) { if (c < w / 2) l = true; else rt = true; } }
    if (l && rt) both++;
  }
  const sinceCar = performance.now() - (S.lastVehicleAt || -1e9);
  G.parkLike = ((softL / third >= 0.2 && softR / third >= 0.2) || both / rows >= 0.3) && sinceCar > 10000;
  G.follow = SEG.paved[G.feet] === 1 && G.softFrac >= 0.1;
  // On the pavement the road counts as "not walkable", which keeps you off it (not in Crossing mode).
  // On a "path" (rather than a pavement) the model's road/path border is usually just a change in the
  // tarmac: only keep off the road there if cars have been around in the last 30 s.
  const avoidRoad = S.mode !== 'crossing' && G.feet !== SEG.road && !G.parkLike &&
    !(G.feet === SEG.labels.indexOf('path') && sinceCar > 30000);
  const ok = v => walk[v] === 1 && !(avoidRoad && v === SEG.road);
  const rays = [];
  for (let k = -RAYS; k <= RAYS; k++) {
    const t = g.maxT * k / RAYS, s = Math.sin(t), c = Math.cos(t);
    let seen = false, start = 0, free = 0, run = 0, firstBad = 0, cls = -1, exit = false, blocked = false;
    let stay = null, offRun = 0; // how far this line stays on the paved path (path-following)
    for (let d = 1; d <= MAX_D + 1e-6; d += 0.25) {
      let bad = 0, out = 0, lab = -1, pavedHere = 0;
      for (let j = 0; j < OFFSETS.length; j++) {
        const o = OFFSETS[j], pt = projectF(d * s + o * c, d * c - o * s, g);
        if (!pt) { out++; continue; }
        const idx = Math.floor(pt[1] * h) * w + Math.floor(pt[0] * w), v = mask[idx];
        if (!ok(v) && !isSelf(idx)) { bad++; lab = v; }
        if (j >= 1 && j <= 3 && SEG.paved[v]) pavedHere++; // the middle three samples
      }
      if (out) { if (!seen) continue; exit = true; break; } // too close to see yet / left the picture
      if (!seen) { seen = true; start = d; free = d; }
      if (G.follow && !blocked && offRun < 2) {
        if (pavedHere >= 2) { stay = d; offRun = 0; } else offRun++;
      }
      if (bad) {
        if (!run) { firstBad = d; cls = lab; }
        if (++run >= 2) { blocked = true; break; }
      } else { run = 0; free = d; }
    }
    if (!seen) { rays.push({ k, t, free: null }); continue; }
    // Blocked at the nearest point the camera can see: it is at most that far (could be closer).
    if (blocked) free = firstBad <= start ? (start <= STOP_D ? 0 : start) : firstBad;
    rays.push({ k, t, free, cls, exit, start, stay: stay ?? (G.follow ? 0 : null) });
  }
  // Smooth over time: obstacles count straight away, "clear" has to persist.
  // If you have turned since the last look, the rays point somewhere new: start afresh.
  if (S.heading != null && G.heading != null && Math.abs(((S.heading - G.heading + 540) % 360) - 180) > 8) G.smooth = [];
  G.heading = S.heading;
  rays.forEach((r, i) => {
    const prev = G.smooth[i];
    if (r.free != null && prev != null && r.free > prev) r.free = prev * 0.6 + r.free * 0.4;
    G.smooth[i] = r.free;
  });
  remember(rays);
  return { rays, maxT: g.maxT };
}

function remember(rays) {
  if (S.heading == null) return;
  const now = performance.now();
  for (const r of rays) {
    if (r.free == null) continue;
    MEM[Math.round(((S.heading + deg(r.t)) % 360 + 360) % 360 / 5) % 72] = { free: r.free, t: now };
  }
}
// Nearest remembered open direction outside the current view: degrees, negative = to your left.
function openInMemory(maxT) {
  if (S.heading == null) return null;
  const now = performance.now(), open = b => { const m = MEM[(b + 72) % 72]; return m && now - m.t < MEM_MS && m.free >= GO_D; };
  let best = null;
  for (let b = 0; b < 72; b++) {
    if (!open(b) || !(open(b - 1) || open(b + 1))) continue; // need a gap at least ~10° wide
    const diff = ((b * 5 - S.heading + 540) % 360) - 180;
    if (Math.abs(diff) <= deg(maxT) || Math.abs(diff) > 120) continue;
    if (!best || Math.abs(diff) < Math.abs(best)) best = diff;
  }
  return best;
}

function navSide() {
  const N = S.nav, step = N && N.steps[N.idx];
  if (!step || !N.pos) return null;
  const d = dist(N.pos, { lon: step.maneuver.location[0], lat: step.maneuver.location[1] });
  const m = step.maneuver.modifier || '';
  return d < 25 ? (m.includes('left') ? 'left' : m.includes('right') ? 'right' : null) : null;
}

const INDOOR_THINGS = new Set(['chair', 'armchair', 'swivel chair', 'box', 'cabinet', 'table', 'desk', 'sofa', 'bed',
  'wardrobe', 'chest of drawers', 'shelf', 'bookcase', 'counter', 'kitchen island', 'case', 'cushion', 'pillow', 'ottoman', 'stool', 'cradle']);
function blockerFromDetector(f0) {
  if (!S.objs || !SEG.frameW || f0 > MAX_D) return null;
  const pt = projectF(0, Math.max(f0, 0.5), geom());
  if (!pt) return null;
  const x = pt[0] * SEG.frameW, y = pt[1] * SEG.frameH;
  const p = S.objs.find(o => o.cls === 'person' && o.score >= 0.6 &&
    x >= o.box[0] - 20 && x <= o.box[0] + o.box[2] + 20 && y >= o.box[1] && y <= o.box[1] + o.box[3] + 30);
  return p ? p.name : null;
}

function decide({ rays, maxT }) {
  const mid = rays[RAYS];
  // Pointing at your feet, the camera sees no context and the ground analysis guesses wildly.
  if (S.hasTilt && S.pitch > 50) return { state: 'unknown', down: true };
  if (mid.free == null) return { state: 'unknown' };
  const f0 = mid.free;
  let name = mid.cls >= 0 ? spoken(SEG.labels[mid.cls]) : 'obstacle';
  // Outdoors, furniture names are usually a misreading (a person's coat seen as a chair, a buggy as a
  // box): just say "obstacle".
  if (OUTDOOR_GROUND.includes(SEG.labels[G.feet]) && INDOOR_THINGS.has(SEG.labels[mid.cls])) name = 'obstacle';
  // The object detector is surer about people: use its name when it sees one where the way is blocked.
  const who = blockerFromDetector(f0);
  if (who) name = who;
  // Otherwise prefer what the ground analysis saw; the object detector's name only when that is
  // unclear (it can mistake hanging coats for a person).
  else if (name === 'obstacle' && S.closest && S.closest.near > 0.5) name = S.closest.name;
  const side = r => (r.t < 0 ? 'left' : 'right'), pref = navSide();
  const onPath = r => G.follow && r.stay != null && r.stay >= GO_D;
  const score = r => Math.abs(r.t) - (pref && side(r) === pref ? rad(6) : 0) - (onPath(r) ? rad(10) : 0);
  if (f0 >= GO_D) {
    // Following a path: does it bend away from straight ahead?
    // Look up to ~6 m ahead: announce the bend as soon as another direction stays on the path
    // clearly (2 m) longer than straight ahead, so there is time to follow it.
    if (G.follow && mid.stay != null && mid.stay < 6) {
      const stays = rays.filter(r => r.free != null && r.free >= GO_D && r.stay >= Math.min(MAX_D - 0.5, mid.stay + 2)).sort((a, b) => score(a) - score(b));
      if (stays.length) return { state: 'bend', dir: side(stays[0]), big: Math.abs(stays[0].t) > rad(9), f0 };
      const edge = rays.filter(r => Math.abs(r.k) >= RAYS - 1 && r.exit && r.stay >= 2).sort((a, b) => b.stay - a.stay);
      if (edge.length) return { state: 'bend', dir: side(edge[0]), big: true, sharp: true, f0 };
      if (mid.stay < 2.5) return { state: 'pathend', f0 };
    }
    return { state: 'go', f0 };
  }
  // A kerb a couple of metres ahead is a reason to steer, not to stop.
  const halt = f0 < STOP_D && !(name === 'kerb' && f0 > 0);
  // 1. A clear direction within view: veer towards the one closest to straight ahead.
  const clear = rays.filter(r => r.free != null && r.free >= GO_D).sort((a, b) => score(a) - score(b));
  if (clear.length) return { state: 'veer', dir: side(clear[0]), big: Math.abs(clear[0].t) > rad(9), halt, name, f0 };
  // 1b. Nothing fully clear, but clearly more room one way: head towards the most room.
  const roomy = rays.filter(r => r.free != null && r.free >= Math.max(STOP_D + 0.4, f0 + 1)).sort((a, b) => b.free - a.free || score(a) - score(b));
  if (roomy.length) return { state: 'veer', dir: side(roomy[0]), big: Math.abs(roomy[0].t) > rad(9), halt, name, f0 };
  // 2. An opening seen a moment ago while sweeping the phone (needs the compass).
  const mem = openInMemory(maxT);
  if (mem != null) return { state: 'turn', dir: mem < 0 ? 'left' : 'right', mem: Math.abs(Math.round(mem / 5) * 5), halt, name, f0 };
  // 3. Ground carries on off the edge of the picture: the path turns.
  const edges = rays.filter(r => Math.abs(r.k) >= RAYS - 1 && r.exit && r.free >= 2.5).sort((a, b) => b.free - a.free || score(a) - score(b));
  if (edges.length) return { state: 'turn', dir: side(edges[0]), halt, name, f0 };
  return { state: halt ? 'stop' : 'slow', name, f0 };
}

function guideText(d) {
  const N = cap(d.name || 'obstacle');
  switch (d.state) {
    case 'go': return 'Go straight.';
    case 'bend': return d.sharp ? `Path turns ${d.dir}. Turn ${d.dir}.` : `Path bends ${d.dir}. ${d.big ? 'Go' : 'Bear'} ${d.dir}.`;
    case 'pathend': return 'End of the path ahead.';
    case 'veer': return d.halt ? `Stop. ${N} ahead. Then ${d.big ? 'go' : 'bear'} ${d.dir}.` : `${N} ahead. ${d.big ? 'Go' : 'Bear'} ${d.dir}.`;
    case 'turn': return `${d.halt ? 'Stop. ' : ''}${N} ahead. ${d.mem ? 'Way open to your' : 'Path turns'} ${d.dir}. Turn ${d.dir} slowly.`;
    case 'slow': return `${N} in ${d.f0 < 2.5 ? 'about ' + (Math.round(d.f0 * 2) / 2) : Math.round(d.f0)} metres. Slow down.`;
    case 'stop': return `Stop. ${N} ahead. Sweep the phone slowly left and right to find a way.`;
    default: return d.down ? 'Raise the phone. It is pointing at the ground.' : 'Point the phone straight ahead.';
  }
}
const GUIDE_SIGN = {
  go: ['↑', 'Go straight', 'go'], veer: ['', '', 'veer'], bend: ['', '', 'veer'], pathend: ['!', 'Path ends', 'slow'], turn: ['', '', 'veer'], slow: ['!', 'Slow down', 'slow'],
  stop: ['■', 'Stop', 'stop'], unknown: ['?', 'Point ahead', 'unknown'],
};
function showGuide(d) {
  const el = $('#guide');
  let [icon, word, cls] = GUIDE_SIGN[d.state];
  if (d.state === 'veer') { icon = d.dir === 'left' ? '↖' : '↗'; word = `${d.big ? 'Go' : 'Bear'} ${d.dir}`; }
  if (d.state === 'turn') { icon = d.dir === 'left' ? '←' : '→'; word = `Turn ${d.dir}`; }
  if (d.state === 'bend') { icon = d.dir === 'left' ? '↖' : '↗'; word = d.sharp ? `Turn ${d.dir}` : `Bear ${d.dir}`; }
  if (d.halt) { cls = 'stop'; word = 'Stop, then ' + word.toLowerCase(); }
  el.className = 'guide ' + cls;
  el.textContent = `${icon} ${word}`;
}
const BUZZ = { go: [40], left: [90], right: [90, 80, 90], turn: [200, 100, 200], stop: [500], slow: [60, 60, 60] };

function guide() {
  const fan = castRays(), d = decide(fan), now = performance.now();
  G.rays = fan.rays; G.at = now;
  const key = d.state + (d.dir || '') + (d.halt ? '!' : '');
  if (key === G.cand) G.count++; else { G.cand = key; G.count = 1; }
  const urgent = d.state === 'stop' || d.halt;
  // More caution than now: act after 1 analysis if it's close, 2 otherwise. Less caution: wait for 3.
  const sNew = severity(d), sNow = G.dcs ? severity(G.dcs) : 0;
  const need = sNew > sNow ? (sNew >= 3 ? 1 : 2) : 3;
  if (key !== G.key && G.count >= need) {                    // a new instruction
    G.key = key; G.dcs = d;
    showGuide(d);
    speakGuide(d, true);
    recGuide(d, true);
  } else if (key === G.key) {                                // same instruction: refresh, repeat now and then
    G.dcs = d;
    const every = urgent ? 3000 : { veer: 4000, turn: 4000, bend: 6000, slow: 5000, pathend: 10000, unknown: 12000 }[d.state];
    if (every && now - G.said > every) speakGuide(d, false);
  }
  recGuide(d, false);
  // Held perfectly upright, the camera can't see the floor within ~2 m of your feet.
  if (S.hasTilt && S.pitch < 8 && S.mode !== 'bus') say('Tilt the phone a little down, so I can see the floor near your feet.', { key: 'tilt-down', cooldown: 45000 });
  if (S.mode !== 'crossing' && G.feet === SEG.road && !G.parkLike) say('You may be on the road.', { key: 'onroad', cooldown: 15000 });
}
const SEV = { go: 0, bend: 1, pathend: 1, unknown: 1, veer: 2, turn: 2, slow: 3, stop: 4 };
const severity = d => (d.halt ? 4 : SEV[d.state] ?? 1);
function speakGuide(d, changed) {
  if (S.mode === 'bus' && d.state !== 'stop' && !d.halt) return; // waiting at a stop: only warn
  G.said = performance.now();
  const buzz = d.halt || d.state === 'stop' ? BUZZ.stop : d.dir ? (d.state === 'turn' ? BUZZ.turn : BUZZ[d.dir]) : BUZZ[d.state];
  say(guideText(d), { urgent: changed || d.state === 'stop' || d.halt, key: 'guide', cooldown: 0, buzz });
}
function resetGuide() {
  Object.assign(G, { key: '', cand: '', count: 0, said: 0, at: 0, dcs: null, rays: null, smooth: [] });
  MEM.fill(null);
  const el = $('#guide'); el.className = 'guide'; el.textContent = '';
}

function top1(map) { let k = -1, n = 0; for (const [key, v] of map) if (v > n) { n = v; k = key; } return k; }

// ---------- Output: speech, beeps, log ----------
function show(text) {
  statusEl.textContent = text;
  const li = document.createElement('li');
  li.textContent = `${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}  ${text}`;
  logEl.prepend(li);
  while (logEl.children.length > 30) logEl.lastChild.remove();
}

// Speak a cue. Each key has a cooldown so the same thing is not repeated constantly.
// Urgent cues interrupt whatever is being said; normal cues are dropped if speech is busy.
function say(text, { urgent = false, key = text, cooldown = 5000, buzz = null } = {}) {
  const now = performance.now();
  if (S.spoken[key] && now - S.spoken[key] < cooldown) return false;
  const synth = window.speechSynthesis;
  if (!urgent && synth && (synth.speaking || synth.pending) && S.voice) return false;
  S.spoken[key] = now;
  text = cap(text);
  show(text);
  if (navigator.vibrate) navigator.vibrate(buzz || (urgent ? [120, 60, 120] : 40));
  if (!S.voice || !synth) return true;
  if (urgent) synth.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = S.rate; u.lang = 'en';
  synth.speak(u);
  return true;
}

const Beep = {
  ac: null,
  init() {
    if (this.ac) return this.ac.resume?.();
    try { this.ac = new (window.AudioContext || window.webkitAudioContext)(); } catch { this.ac = null; }
  },
  tone(freq, dur = 0.08, pan = 0, vol = 0.22) {
    const ac = this.ac; if (!ac) return;
    const t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
    o.type = 'sine'; o.frequency.value = freq;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(vol, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g);
    if (ac.createStereoPanner) { const p = ac.createStereoPanner(); p.pan.value = Math.max(-1, Math.min(1, pan)); g.connect(p).connect(ac.destination); }
    else g.connect(ac.destination);
    o.start(t); o.stop(t + dur + 0.02);
  },
  chime() { [660, 880, 1100].forEach((f, i) => setTimeout(() => this.tone(f, 0.15, 0, 0.3), i * 160)); },
};

// Sound guidance (best with headphones):
//   go: a soft tick every 1.4 s (all is well)      veer / turn: tones in the ear of the side to go to
//   slow: steady mid beeps                          stop: fast high beeps
function beepTick() {
  if (!S.running) return;
  let wait = 400;
  const d = G.dcs && performance.now() - G.at < 1500 ? G.dcs : null;
  const pan = d && d.dir === 'left' ? -1 : d && d.dir === 'right' ? 1 : 0;
  if (S.beeps && d && !(S.mode === 'bus' && d.state !== 'stop' && !d.halt)) {
    if (d.state === 'stop' || d.halt) { Beep.tone(1000, 0.06, pan, 0.28); wait = 260; }
    else if (G.fastUntil > performance.now()) { Beep.tone(850, 0.06, 0, 0.24); wait = 300; } // fast-lane warning
    else if (d.state === 'go') { Beep.tone(330, 0.05, 0, 0.07); wait = 1400; }
    else if (d.state === 'bend') { Beep.tone(600, 0.06, pan, 0.18); wait = d.big ? 450 : 750; }
    else if (d.state === 'pathend') { Beep.tone(500, 0.08, 0, 0.15); wait = 900; }
    else if (d.state === 'veer') { Beep.tone(660, 0.07, pan, 0.22); wait = d.big ? 380 : 650; }
    else if (d.state === 'turn') { Beep.tone(520, 0.06, pan, 0.22); setTimeout(() => Beep.tone(520, 0.06, pan, 0.22), 130); wait = 800; }
    else if (d.state === 'slow') { Beep.tone(800, 0.07, 0, 0.2); wait = 500; }
  } else if (S.beeps && SEG.failed && S.closest) { // fallback without ground analysis
    Beep.tone(400 + 700 * S.closest.near, 0.07, (S.closest.cx - 0.5) * 2);
    wait = 1100 - 900 * S.closest.near;
  }
  clearTimeout(S.beepTimer);
  S.beepTimer = setTimeout(beepTick, wait);
}

// ---------- Camera + model ----------
async function start() {
  Beep.init();
  askSensors(); // tilt + compass; iOS asks permission, which must happen straight after the tap
  // iOS only allows speech after a tap: speak something short now to unlock it.
  if (window.speechSynthesis) { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(' ')); }
  if (!window.isSecureContext) return say('This page must be opened over https for the camera to work.', { urgent: true });
  if (!navigator.mediaDevices?.getUserMedia) return say('This browser cannot use the camera.', { urgent: true });

  startBtn.disabled = true;
  try {
    say('Starting camera', { urgent: true, cooldown: 0 });
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    video.srcObject = S.stream;
    await video.play();
    if (!S.model) {
      show('Loading the recognition model. This takes a few seconds the first time.');
      try { await tf.setBackend('webgl'); } catch {}
      await tf.ready();
      S.model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
    }
    initSeg();
    await keepAwake();
    S.running = true;
    startBtn.textContent = 'Turn guide off';
    startBtn.classList.add('on');
    say(`Guide on. ${modeLabel()} mode.`, { urgent: true, cooldown: 0 });
    loop();
    beepTick();
  } catch (e) {
    console.error(e);
    stop();
    const denied = e && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
    say(denied ? 'Camera permission was refused. Allow camera access for this site in Settings, then try again.'
               : `Could not start: ${e && e.message ? e.message : e}`, { urgent: true, cooldown: 0 });
  } finally {
    startBtn.disabled = false;
  }
}

function stop() {
  S.running = false;
  S.closest = null;
  resetGuide();
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  S.stream = null;
  video.srcObject = null;
  S.wake?.release?.().catch(() => {});
  S.wake = null;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.textContent = 'Start guide';
  startBtn.classList.remove('on');
}

async function keepAwake() {
  try { if ('wakeLock' in navigator) S.wake = await navigator.wakeLock.request('screen'); } catch {}
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && S.running) keepAwake();
});

async function loop() {
  if (!S.running) return;
  pumpSeg();
  if (video.readyState >= 2 && !S.busy) {
    S.busy = true;
    try {
      const preds = await S.model.detect(video, 20, 0.45);
      if (S.running) process(preds);
    } catch (e) { console.error(e); }
    S.busy = false;
  }
  requestAnimationFrame(loop);
}

// ---------- Understanding the scene ----------
// Turns raw boxes into: where it is (left / ahead / right), whether it is in the
// walking corridor, and a 0..1 "nearness" estimated from how much of the frame it fills.
function analyse(preds, W, H) {
  const out = [];
  for (const p of preds) {
    const name = NAMES[p.class];
    if (!name) continue;
    const [x, y, w, h] = p.bbox;
    const cx = (x + w / 2) / W, hn = h / H, wn = w / W, bottom = (y + h) / H;
    // Rough distance in metres: from a person's height in the picture, or from where a thing
    // meets the ground (see groundDist).
    const { tv } = cam(W, H);
    let metres = null;
    const cutOff = y + h > H - 3; // runs off the bottom of the picture: it is right at your feet
    if (p.class === 'person' && y > 2 && !cutOff) metres = 1.7 / (hn * 2 * tv); // people are ~1.7 m tall
    else if (!cutOff && p.class !== 'traffic light') { const g = groundDist(bottom, tv); if (g !== Infinity) metres = g; }
    let near;
    if (p.class === 'traffic light') near = 0; // never an obstacle
    else if (metres != null) near = Math.max(0, Math.min(1, 1 - (metres - 1) / 6));
    else if (cutOff) near = Math.max(0.7, Math.min(1, Math.max(hn, wn)));
    else near = Math.min(0.5, Math.max(hn, wn)); // above the horizon: can't judge, assume not close
    if (metres != null) metres = Math.max(1, Math.round(metres));
    const side = cx < 0.33 ? 'left' : cx > 0.67 ? 'right' : 'ahead';
    const inPath = x / W < 0.7 && (x + w) / W > 0.3;
    out.push({ cls: p.class, name, score: p.score, cx, near, side, inPath, metres, cutOff, box: p.bbox });
  }
  return out;
}

// With the carry setting on: is this detection mostly the buggy (or dog) you walk with?
function overSelf(o, W, H) {
  if (!SELF || !S.carry) return false;
  const { w, h } = SEG, [x, y, bw, bh] = o.box;
  let n = 0, hit = 0;
  for (let r = Math.floor(y / H * h); r < Math.min(h, Math.ceil((y + bh) / H * h)); r++)
    for (let c = Math.floor(x / W * w); c < Math.min(w, Math.ceil((x + bw) / W * w)); c++) { n++; if (isSelf(r * w + c)) hit++; }
  return n > 0 && hit / n >= 0.3;
}

function where(o) { return o.side === 'ahead' ? 'ahead' : `on your ${o.side}`; }

function process(preds) {
  const W = video.videoWidth, H = video.videoHeight;
  if (!W || !H) return;
  const objs = analyse(preds, W, H).filter(o => !overSelf(o, W, H));
  S.objs = objs;

  const inPath = objs.filter(o => o.inPath && o.near > 0.3 && !(S.mode === 'bus' && o.cls === 'bus')).sort((a, b) => b.near - a.near);
  S.closest = inPath[0] || null;

  // A real car or motorbike shows up further away first; something at your feet that looks like one
  // is usually a buggy or a bin, so it doesn't count when deciding whether this is a park path.
  if (objs.some(o => VEHICLES.has(o.cls) && o.cls !== 'bicycle' && !o.cutOff && (o.metres == null || o.metres >= 3)))
    S.lastVehicleAt = performance.now();
  fastWarn();
  obstacleCues(objs, inPath);
  lightCue(objs);
  if (S.mode === 'crossing') zebraCue(W, H); else S.zebra.side = null;
  if (S.mode === 'bus') busCue(objs, W);
  draw(objs, W, H);
}

// The object detector runs several times faster than the ground analysis. If it sees someone or
// something step into your path while the guide still says go, warn at once; directions follow.
function fastWarn() {
  const now = performance.now(), c = S.closest;
  if (!G.dcs || now - G.at > 1500 || S.mode === 'bus' || !c || c.cls === 'traffic light') return;
  if (severity(G.dcs) >= 2) return; // already warning
  const close = c.metres != null ? c.metres <= GO_D : c.near > 0.7;
  if (!close) return;
  G.fastUntil = now + 1500;
  say(`${c.name} ahead${c.metres != null ? `, ${c.metres} metres` : ''}.`, { urgent: true, key: 'fast:' + c.cls, cooldown: 5000, buzz: BUZZ.slow });
}

function obstacleCues(objs, inPath) {
  const now = performance.now();
  if (G.dcs && now - G.at < 1500) {
    // Guidance handles the path. Only warn about vehicles and bikes close beside you.
    if (S.mode === 'walk') for (const o of objs) {
      if (o.inPath || !VEHICLES.has(o.cls) || o.near < 0.5) continue;
      say(`${o.name} ${where(o)}`, { key: `side:${o.cls}:${o.side}`, cooldown: 9000 });
    }
    return;
  }
  // Fallback when ground analysis is not available: announce recognised things.
  const top = inPath[0];
  if (top) {
    if (top.near > 0.78) { // closer than about 2.3 m
      const vehicle = VEHICLES.has(top.cls) && top.cls !== 'bicycle';
      say(vehicle ? `Stop. ${top.name} right in front` : `${top.name} very close, ${where(top)}`,
        { urgent: true, key: 'close:' + top.cls, cooldown: 5000 });
    } else {
      const dist = top.metres ? `, about ${top.metres} metres` : '';
      say(`${top.name} ${where(top)}${dist}`, { key: `path:${top.cls}:${top.side}`, cooldown: 6000 });
    }
  }
  // Moving things beside you (people, bikes, cars) that are close, outside crossing mode.
  if (S.mode !== 'crossing') {
    for (const o of objs) {
      if (o.inPath || !MOVERS.has(o.cls) || o.near < 0.45) continue;
      say(`${o.name} ${where(o)}`, { key: `side:${o.cls}:${o.side}`, cooldown: 9000 });
    }
  }
}

// ---------- Crossing light colour ----------
// Looks at the lit pixels inside the largest traffic-light box and decides red (or orange hand) vs green.
function lightColour(box) {
  const [x, y, w, h] = box;
  if (w < 5 || h < 8) return null;
  const sw = Math.min(48, Math.round(w)), sh = Math.min(96, Math.round(h));
  work.width = sw; work.height = sh;
  wctx.drawImage(video, x, y, w, h, 0, 0, sw, sh);
  const d = wctx.getImageData(0, 0, sw, sh).data;
  let red = 0, green = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2];
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    if (max < 140 || (max - min) / max < 0.4) continue; // not a bright coloured pixel
    let hue;
    if (max === r) hue = 60 * (((g - b) / (max - min)) % 6);
    else if (max === g) hue = 60 * ((b - r) / (max - min) + 2);
    else hue = 60 * ((r - g) / (max - min) + 4);
    if (hue < 0) hue += 360;
    if (hue < 22 || hue > 335) red++;
    else if (hue < 48) red += 0.7;          // orange "don't walk" hand
    else if (hue >= 110 && hue <= 200) green++; // green / cyan-green LEDs
  }
  const n = sw * sh;
  if (red + green < n * 0.02) return null;
  if (red > green * 1.5) return 'red';
  if (green > red * 1.5) return 'green';
  return null;
}

function lightCue(objs) {
  const lights = objs.filter(o => o.cls === 'traffic light').sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3]);
  const L = S.light;
  const st = lights.length ? lightColour(lights[0].box) : null;
  if (lights.length) lights[0].colour = st;
  if (!st) return;
  // Require the same colour in 3 frames in a row before announcing.
  if (st === L.cand) L.count++; else { L.cand = st; L.count = 1; }
  if (L.count < 3) return;
  const changed = st !== L.state;
  L.state = st;
  const crossing = S.mode === 'crossing';
  if (st === 'red') say(crossing ? 'Signal red. Wait.' : 'Traffic light ahead, red',
    { urgent: crossing && changed, key: 'light', cooldown: changed ? 0 : (crossing ? 8000 : 20000) });
  else say(crossing ? 'Signal green. Listen for traffic before crossing.' : 'Traffic light ahead, green',
    { urgent: crossing && changed, key: 'light', cooldown: changed ? 0 : (crossing ? 8000 : 20000) });
}

// ---------- Zebra crossing stripes (experimental) ----------
// In the lower half of the picture, counts columns where brightness flips between light and dark
// several times going up the image: that is what painted stripes look like from the kerb.
function zebraCue(W, H) {
  const sw = 80, sh = 48, top = H * 0.45;
  work.width = sw; work.height = sh;
  wctx.drawImage(video, 0, top, W, H - top, 0, 0, sw, sh);
  const d = wctx.getImageData(0, 0, sw, sh).data;
  const g = new Float32Array(sw * sh);
  for (let i = 0; i < g.length; i++) g[i] = 0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2];
  let cols = 0, sumX = 0;
  for (let x = 0; x < sw; x++) {
    let mean = 0;
    for (let y = 0; y < sh; y++) mean += g[y * sw + x];
    mean /= sh;
    let state = 0, flips = 0, brightRows = 0;
    for (let y = 0; y < sh; y++) {
      const v = g[y * sw + x];
      const s = v > mean + 30 ? 1 : v < mean - 30 ? -1 : 0;
      if (s === 1) brightRows++;
      if (s && s !== state) { if (state) flips++; state = s; }
    }
    if (flips >= 4 && brightRows > sh * 0.2) { cols++; sumX += x; }
  }
  const Z = S.zebra;
  let side = null;
  if (cols > sw * 0.3) {
    const c = sumX / cols / sw;
    side = c < 0.4 ? 'left' : c > 0.6 ? 'right' : 'ahead';
  }
  if (side === Z.cand) Z.count++; else { Z.cand = side; Z.count = 1; }
  if (Z.count < 4) return;
  Z.side = side;
  if (!side) return;
  const msg = side === 'ahead' ? 'Crossing stripes straight ahead' : `Crossing stripes to your ${side}. Turn slightly ${side}.`;
  say(msg, { key: 'zebra', cooldown: side === 'ahead' ? 10000 : 5000 });
}

// ---------- Bus recognition ----------
function busCue(objs, W) {
  const buses = objs.filter(o => o.cls === 'bus').sort((a, b) => b.box[2] - a.box[2]);
  if (!buses.length) return;
  const bus = buses[0];
  if (!S.busRoute) { say(`Bus ${where(bus)}`, { key: 'bus', cooldown: 8000 }); return; }
  say(`Bus ${where(bus)}. Checking the number.`, { key: 'bus', cooldown: 12000 });
  const now = performance.now();
  if (!S.ocrBusy && now - S.lastOcr > 1500 && bus.box[2] / W > 0.18) readBusSign(bus.box);
}

let ocrWorkerP = null;
function loadScript(src) {
  return new Promise((ok, fail) => {
    const s = document.createElement('script');
    s.src = src; s.onload = ok; s.onerror = () => fail(new Error('Could not load ' + src));
    document.head.append(s);
  });
}
function getOcr() {
  ocrWorkerP ||= (async () => {
    if (!window.Tesseract) await loadScript(TESSERACT_URL);
    return Tesseract.createWorker('eng');
  })().catch(e => { ocrWorkerP = null; throw e; });
  return ocrWorkerP;
}

// Copy part of the current frame (in video pixels) to a canvas, upscaled for OCR.
function grab(x, y, w, h, targetW) {
  const c = document.createElement('canvas');
  const scale = Math.max(1, targetW / w);
  c.width = Math.round(w * scale); c.height = Math.round(h * scale);
  c.getContext('2d').drawImage(video, x, y, w, h, 0, 0, c.width, c.height);
  return c;
}

function norm(s) { return String(s).toUpperCase().replace(/[^A-Z0-9]/g, ''); }

async function readBusSign(box) {
  S.ocrBusy = true; S.lastOcr = performance.now();
  try {
    const [x, y, w, h] = box;
    // The route number is usually on the sign across the top of the front.
    const img = grab(x, y, w, h * 0.45, 900);
    const ocr = await getOcr();
    await ocr.setParameters({ tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -' });
    const { data } = await ocr.recognize(img);
    const tokens = (data.text.match(/[A-Za-z0-9]+/g) || []).map(norm);
    const target = norm(S.busRoute);
    if (target && tokens.includes(target)) {
      Beep.chime();
      say(`Your bus, ${S.busRoute}, is here.`, { urgent: true, key: 'mybus', cooldown: 6000 });
    } else {
      const num = tokens.find(t => /\d/.test(t) && t.length <= 4);
      if (num) say(`Bus ${num}. Not yours.`, { key: 'bus:' + num, cooldown: 10000 });
    }
  } catch (e) {
    console.error(e);
    say('Could not read the bus sign.', { key: 'ocrerr', cooldown: 15000 });
  } finally {
    S.ocrBusy = false;
  }
}

async function readText() {
  if (!S.running) return say('Tap Start guide first.', { urgent: true, cooldown: 0 });
  say('Reading', { urgent: true, cooldown: 0 });
  for (let i = 0; S.ocrBusy && i < 100; i++) await new Promise(r => setTimeout(r, 100));
  S.ocrBusy = true;
  try {
    const W = video.videoWidth, H = video.videoHeight;
    const img = grab(0, 0, W, H, 1280);
    const ocr = await getOcr();
    await ocr.setParameters({ tessedit_char_whitelist: '' });
    const { data } = await ocr.recognize(img);
    const lines = (data.lines || []).filter(l => l.confidence > 55 && /[A-Za-z0-9]{2,}/.test(l.text)).map(l => l.text.trim());
    say(lines.length ? lines.join('. ') : 'No readable text found. Move closer or hold the phone steadier.', { urgent: true, cooldown: 0 });
  } catch (e) {
    console.error(e);
    say('Text reading failed to load. Check your internet connection.', { urgent: true, cooldown: 0 });
  } finally {
    S.ocrBusy = false;
  }
}

// ---------- "What's ahead?" ----------
function describe() {
  if (!S.running) return say('Tap Start guide first.', { urgent: true, cooldown: 0 });
  const groups = new Map();
  for (const o of S.objs) {
    if (o.cls === 'traffic light') continue;
    const k = o.cls + '|' + o.side;
    groups.set(k, (groups.get(k) || []).concat(o));
  }
  const parts = [];
  for (const list of groups.values()) {
    const o = list[0], n = list.length;
    const name = n > 1 ? `${n} ${PLURAL[o.cls] || o.name + 's'}` : `a ${o.name}`;
    const close = list.some(x => x.near > 0.5) ? ', close' : '';
    parts.push(`${name} ${where(o)}${close}`);
  }
  if (S.light.state) parts.push(`traffic light ${S.light.state}`);
  if (S.zebra.side) parts.push(`crossing stripes ${S.zebra.side === 'ahead' ? 'ahead' : 'to your ' + S.zebra.side}`);
  const lead = [];
  const d = G.dcs && performance.now() - G.at < 2000 ? G.dcs : null;
  if (d && d.state === 'unknown') lead.push('I cannot see the ground. Hold the phone upright, pointing forward.');
  else if (d) {
    const f = G.rays[RAYS].free;
    lead.push(f >= GO_D ? `Straight ahead is clear for at least ${Math.floor(f)} metres.`
      : `Straight ahead: ${d.name} ${f === 0 ? 'right in front of you' : 'in about ' + Math.round(f) + ' metres'}.`);
    if (d.state !== 'go') lead.push(guideText(d).replace(/^Stop\. .*? ahead\. (Then )?/, '').replace(/^.*? ahead\. /, '').replace(/^./, c => c.toUpperCase()));
    if (G.feet >= 0 && SEG.walk[G.feet]) lead.push(`You are on ${SEG.labels[G.feet]}.`);
  } else if (SEG.failed) lead.push('Ground analysis is not working, so walls and poles are not detected.');
  else lead.push('Ground analysis is still loading.');
  say(lead.join(' ') + (parts.length ? ' I also see ' + parts.join('; ') + '.' : ''), { urgent: true, cooldown: 0 });
}

// ---------- Drawing (for sighted helpers testing it) ----------
function draw(objs, W, H) {
  if (overlay.width !== W) overlay.width = W;
  if (overlay.height !== H) overlay.height = H;
  octx.clearRect(0, 0, W, H);
  octx.lineWidth = Math.max(3, W / 200);
  octx.font = `bold ${Math.round(W / 28)}px sans-serif`;
  drawScene(W, H);
  for (const o of objs) {
    const [x, y, w, h] = o.box;
    let col = '#ffffff';
    if (o.cls === 'traffic light') col = o.colour === 'red' ? '#ff4d4d' : o.colour === 'green' ? '#3ddc84' : '#ffffff';
    else if (o.inPath && o.near > 0.78) col = '#ff4d4d';
    else if (o.inPath && o.near > 0.3) col = '#ffd400';
    octx.strokeStyle = col;
    octx.strokeRect(x, y, w, h);
    const label = o.name + (o.metres ? ` ~${o.metres}m` : '') + (o.colour ? ` ${o.colour}` : '');
    const tw = octx.measureText(label).width + 12, th = W / 22;
    octx.fillStyle = col;
    octx.fillRect(x, Math.max(0, y - th), tw, th);
    octx.fillStyle = '#000';
    octx.fillText(label, x + 6, Math.max(th * 0.8, y - th * 0.2));
  }
  if (S.zebra.side) {
    octx.fillStyle = 'rgba(255,255,255,.85)';
    octx.fillText(`stripes: ${S.zebra.side}`, 12, H - 16);
  }
}

// Walkable ground tinted green; each guidance line drawn as far as it stays clear
// (green = clear for GO_D metres, yellow = shorter, red = blocked very close).
function drawScene(W, H) {
  if (!G.rays || !SEG.mask || performance.now() - G.at > 1500) return;
  const { mask, w, h, walk } = SEG, cw = W / w, ch = H / h, g = geom();
  octx.fillStyle = 'rgba(61,220,132,.25)';
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) if (walk[mask[r * w + c]]) octx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
  for (const r of G.rays) {
    if (r.free == null) continue;
    const a = projectF(r.start * Math.sin(r.t), r.start * Math.cos(r.t), g);
    if (!a) continue;
    const e = Math.max(r.start + 0.3, r.free); // blocked straight away: still draw a short red stub
    const b = projectF(e * Math.sin(r.t), e * Math.cos(r.t), g) || a;
    octx.strokeStyle = r.free >= GO_D ? '#3ddc84' : r.free >= STOP_D ? '#ffd400' : '#ff4d4d';
    octx.lineWidth = r.k === 0 ? Math.max(6, W / 90) : Math.max(3, W / 220);
    octx.beginPath(); octx.moveTo(a[0] * W, a[1] * H); octx.lineTo(b[0] * W, b[1] * H); octx.stroke();
  }
  // How long one ground analysis takes on this phone (for testing).
  octx.save();
  octx.font = `bold ${Math.round(W / 30)}px sans-serif`;
  octx.fillStyle = 'rgba(0,0,0,.6)'; octx.fillRect(8, 8, W / 3, W / 22);
  octx.fillStyle = '#fff'; octx.fillText(`${SEG.backend || ''} ${SEG.ms} ms`, 14, 8 + W / 30);
  octx.restore();
}

// ---------- Walking navigation (OpenStreetMap) ----------
function dist(a, b) {
  const dLat = rad(b.lat - a.lat), dLon = rad(b.lon - a.lon);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a.lat)) * Math.cos(rad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}
function bearing(a, b) {
  const y = Math.sin(rad(b.lon - a.lon)) * Math.cos(rad(b.lat));
  const x = Math.cos(rad(a.lat)) * Math.sin(rad(b.lat)) - Math.sin(rad(a.lat)) * Math.cos(rad(b.lat)) * Math.cos(rad(b.lon - a.lon));
  return (deg(Math.atan2(y, x)) + 360) % 360;
}
// Distance from point p to segment a-b, in metres (flat approximation, fine at street scale).
function distToSeg(p, a, b) {
  const k = Math.cos(rad(p.lat)) * R * Math.PI / 180, m = R * Math.PI / 180;
  const ax = (a.lon - p.lon) * k, ay = (a.lat - p.lat) * m, bx = (b.lon - p.lon) * k, by = (b.lat - p.lat) * m;
  const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / L)) : 0;
  return Math.hypot(ax + t * dx, ay + t * dy);
}
const COMPASS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'];
const cardinal = b => COMPASS[Math.round(b / 45) % 8];

function instruction(step) {
  const m = step.maneuver, road = step.name ? ` onto ${step.name}` : '';
  switch (m.type) {
    case 'depart': return `Head ${cardinal(m.bearing_after)}${step.name ? ' on ' + step.name : ''}`;
    case 'arrive': return `You have arrived${m.modifier && m.modifier !== 'straight' ? `. Destination on your ${m.modifier.replace(/^(slight|sharp) /, '')}` : ''}`;
    case 'roundabout': case 'rotary': return `At the roundabout, take exit ${m.exit || ''}${road}`;
    default:
      if (!m.modifier || m.modifier === 'straight') return `Continue straight${road}`;
      if (m.modifier === 'uturn') return 'Turn around';
      return `Turn ${m.modifier}${road}`;
  }
}

function getPosition() {
  return new Promise((ok, fail) => navigator.geolocation.getCurrentPosition(
    p => ok({ lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy }), fail,
    { enableHighAccuracy: true, timeout: 15000, maximumAge: 5000 }));
}

// Compass heading (for directions) and tilt (so distances stay right when the phone tips forward).
let sensorsAsked = false;
async function askSensors() {
  if (sensorsAsked) return;
  sensorsAsked = true;
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission)
      await DeviceOrientationEvent.requestPermission();
  } catch {}
  const onOri = e => {
    if (typeof e.webkitCompassHeading === 'number') S.heading = e.webkitCompassHeading;
    else if (e.absolute && typeof e.alpha === 'number') S.heading = (360 - e.alpha) % 360;
    // Upright portrait phone: beta = 90. Tipping the top away (camera looking down) lowers beta.
    if (typeof e.beta === 'number' && Math.abs(e.gamma || 0) < 45) {
      const p = Math.max(-40, Math.min(70, 90 - e.beta));
      S.pitch = S.pitch * 0.85 + p * 0.15;
      S.hasTilt = true;
    }
  };
  window.addEventListener('deviceorientationabsolute', onOri);
  window.addEventListener('deviceorientation', onOri);
}

async function findPlaces(q) {
  const list = $('#results');
  list.innerHTML = '';
  say('Searching', { urgent: true, cooldown: 0 });
  let here = null;
  try { here = await getPosition(); } catch {}
  let url = `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=5&q=${encodeURIComponent(q)}`;
  if (here) url += `&viewbox=${here.lon - 0.15},${here.lat + 0.15},${here.lon + 0.15},${here.lat - 0.15}`;
  try {
    const res = await fetch(url, { headers: { Accept: 'application/json' } });
    const places = await res.json();
    if (!places.length) return say('No places found. Try adding the city name.', { urgent: true, cooldown: 0 });
    for (const p of places) {
      const li = document.createElement('li'), b = document.createElement('button');
      const to = { lat: +p.lat, lon: +p.lon };
      const d = here ? ` (${(dist(here, to) / 1000).toFixed(1)} km)` : '';
      b.textContent = p.display_name + d;
      b.addEventListener('click', () => { list.innerHTML = ''; startRoute(to, p.name || p.display_name.split(',')[0]); });
      li.append(b); list.append(li);
    }
    say(`${places.length} result${places.length > 1 ? 's' : ''}. Choose one from the list.`, { urgent: true, cooldown: 0 });
    list.querySelector('button').focus();
  } catch (e) {
    console.error(e);
    say('Search failed. Check your internet connection.', { urgent: true, cooldown: 0 });
  }
}

async function fetchRoute(from, to) {
  const url = `https://routing.openstreetmap.de/routed-foot/route/v1/driving/${from.lon},${from.lat};${to.lon},${to.lat}?steps=true&overview=full&geometries=geojson`;
  const res = await fetch(url);
  const j = await res.json();
  if (j.code !== 'Ok' || !j.routes?.length) throw new Error('No walking route found');
  const r = j.routes[0];
  return {
    steps: r.legs.flatMap(l => l.steps),
    line: r.geometry.coordinates.map(([lon, lat]) => ({ lat, lon })),
    distance: r.distance, duration: r.duration,
  };
}

async function startRoute(to, label) {
  Beep.init();
  await askSensors();
  try {
    say(`Planning a walking route to ${label}`, { urgent: true, cooldown: 0 });
    const here = await getPosition();
    const route = await fetchRoute(here, to);
    endRoute(true);
    S.nav = { to, label, ...route, idx: 1, pre: -1, off: 0, lastReroute: 0, lastHint: 0, watch: null, pos: here, weakSaid: false };
    S.nav.watch = navigator.geolocation.watchPosition(onPos, e => console.warn(e),
      { enableHighAccuracy: true, maximumAge: 2000, timeout: 20000 });
    $('#routeBox').hidden = false;
    const mins = Math.max(1, Math.round(route.duration / 60));
    $('#routeInfo').textContent = `To ${label}: ${Math.round(route.distance)} m, about ${mins} min walking.`;
    say(`${Math.round(route.distance)} metres, about ${mins} minutes. ${instruction(route.steps[0])}.`, { urgent: true, cooldown: 0 });
  } catch (e) {
    console.error(e);
    say(e.code === 1 ? 'Location permission was refused. Allow location for this site in Settings.'
      : `Could not plan a route. ${e.message || ''}`, { urgent: true, cooldown: 0 });
  }
}

function onPos(p) {
  const N = S.nav; if (!N) return;
  const pos = { lat: p.coords.latitude, lon: p.coords.longitude };
  const acc = p.coords.accuracy;
  N.pos = pos;
  if (acc > 30 && !N.weakSaid) { N.weakSaid = true; say(`Location is only accurate to about ${Math.round(acc)} metres here.`, { key: 'gps' }); }
  const step = N.steps[N.idx];
  if (!step) return;
  const target = { lon: step.maneuver.location[0], lat: step.maneuver.location[1] };
  const d = dist(pos, target);
  if (d < Math.max(10, Math.min(acc, 20))) {
    say(instruction(step), { urgent: true, cooldown: 0 });
    if (step.maneuver.type === 'arrive') { Beep.chime(); return endRoute(true); }
    N.idx++; N.pre = -1;
  } else if (d < 40 && N.pre !== N.idx) {
    N.pre = N.idx;
    say(`In ${Math.round(d / 5) * 5} metres, ${instruction(step).charAt(0).toLowerCase() + instruction(step).slice(1)}`, { urgent: true, cooldown: 0 });
  }
  // Off the route? Re-plan, at most every 20 s, only with a decent GPS fix.
  let off = Infinity;
  for (let i = 1; i < N.line.length; i++) off = Math.min(off, distToSeg(pos, N.line[i - 1], N.line[i]));
  N.off = off > 35 && acc < 30 ? N.off + 1 : 0;
  const now = Date.now();
  if (N.off >= 2 && now - N.lastReroute > 20000) {
    N.lastReroute = now;
    say('You seem to be off the route. Re-planning.', { urgent: true, cooldown: 0 });
    fetchRoute(pos, N.to).then(r => { if (S.nav === N) Object.assign(N, r, { idx: 1, pre: -1, off: 0 }); say(instruction(r.steps[0]), { urgent: true, cooldown: 0 }); })
      .catch(() => say('Could not re-plan the route.', { urgent: true, cooldown: 0 }));
  }
  // Gentle heading hint if walking well away from the next turn's direction.
  if (S.heading != null && now - N.lastHint > 15000 && d > 25) {
    const diff = ((bearing(pos, target) - S.heading + 540) % 360) - 180;
    if (Math.abs(diff) > 50) { N.lastHint = now; whichWay(); }
  }
}

function whichWay() {
  const N = S.nav;
  if (!N) return say('No route active.', { urgent: true, cooldown: 0 });
  const step = N.steps[N.idx] || N.steps[N.steps.length - 1];
  const target = { lon: step.maneuver.location[0], lat: step.maneuver.location[1] };
  const d = Math.round(dist(N.pos, target));
  if (S.heading == null) return say(`Next: ${instruction(step)}, in ${d} metres. Head ${cardinal(bearing(N.pos, target))}.`, { urgent: true, cooldown: 0 });
  const diff = ((bearing(N.pos, target) - S.heading + 540) % 360) - 180;
  const a = Math.abs(diff), side = diff < 0 ? 'left' : 'right';
  const dir = a < 20 ? 'Straight ahead' : a < 60 ? `Slightly ${side}` : a < 135 ? `Turn ${side}` : 'Turn around';
  say(`${dir}. ${d} metres to the next point.`, { urgent: true, cooldown: 0 });
}

function endRoute(silent) {
  if (S.nav?.watch != null) navigator.geolocation.clearWatch(S.nav.watch);
  S.nav = null;
  $('#routeBox').hidden = true;
  if (silent !== true) say('Route ended.', { urgent: true, cooldown: 0 });
}

// ---------- Walk recorder (for finding and fixing mistakes) ----------
// Keeps, on this phone only, a small snapshot with the analysis drawn on it plus the raw numbers behind
// each instruction: at every change and every 1.5 s. "Mark a mistake" flags the moment. "Save recording"
// downloads one HTML file that can be opened in any browser and sent to the developer.
const REC = { on: false, items: [], lastSnap: 0, started: 0, marks: 0 };
const REC_MAX = 500;
const recCanvas = document.createElement('canvas');
function recSnap() {
  const W = video.videoWidth, H = video.videoHeight;
  if (!W || !H) return null;
  recCanvas.width = 240; recCanvas.height = Math.round(240 * H / W);
  const c = recCanvas.getContext('2d');
  c.drawImage(video, 0, 0, recCanvas.width, recCanvas.height);
  c.drawImage(overlay, 0, 0, recCanvas.width, recCanvas.height);
  return recCanvas.toDataURL('image/jpeg', 0.6);
}
function b64(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i += 0x8000) out += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(out);
}
function recEntry(kind, d) {
  return {
    t: Math.round(performance.now() - REC.started), kind, mode: S.mode,
    state: d ? d.state : null, dir: d && d.dir || null, halt: !!(d && d.halt), name: d && d.name || null,
    text: d ? guideText(d) : null,
    free: G.rays ? G.rays.map(r => (r.free == null ? null : +r.free.toFixed(2))) : null,
    pitch: +S.pitch.toFixed(1), heading: S.heading == null ? null : Math.round(S.heading), height: S.height,
    feet: G.feet >= 0 ? SEG.labels[G.feet] : null, carry: !!S.carry,
    mask: SEG.mask ? b64(SEG.mask) : null, mw: SEG.w, mh: SEG.h, fw: SEG.frameW, fh: SEG.frameH, segMs: SEG.ms, backend: SEG.backend,
    img: recSnap(),
  };
}
function recGuide(d, changed) {
  if (!REC.on || !S.running) return;
  const now = performance.now();
  if (!changed && now - REC.lastSnap < 1500) return;
  REC.lastSnap = now;
  REC.items.push(recEntry(changed ? 'change' : 'tick', d));
  // Stay within memory: drop the oldest routine snapshot, never a marked moment.
  if (REC.items.length > REC_MAX) { const i = REC.items.findIndex(x => x.kind === 'tick'); REC.items.splice(i >= 0 ? i : 0, 1); }
  recUI();
}
function recMark() {
  if (!REC.on) return;
  if (!S.running) return say('Start the guide first.', { urgent: true, cooldown: 0 });
  REC.items.push(recEntry('mark', G.dcs));
  REC.marks++;
  recUI();
  say('Marked.', { urgent: true, cooldown: 0 });
}
function recUI() {
  $('#recCount').textContent = `${REC.items.length} snapshots, ${REC.marks} mistake${REC.marks === 1 ? '' : 's'} marked`;
}
function recSave() {
  if (!REC.items.length) return say('Nothing recorded yet.', { urgent: true, cooldown: 0 });
  const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const when = new Date();
  const cards = REC.items.map((x, i) => `<figure class="${x.kind}"><img src="${x.img || ''}" alt=""><figcaption><b>#${i} ${(x.t / 1000).toFixed(1)} s ${x.kind === 'mark' ? '· MARKED MISTAKE' : x.kind === 'change' ? '· new instruction' : ''}</b><br>${esc(x.text)}<br><small>free: ${esc((x.free || []).map(f => f == null ? '-' : f.toFixed(1)).join(' '))}<br>tilt ${esc(x.pitch)}° · heading ${esc(x.heading)} · on ${esc(x.feet)} · ${esc(x.mode)}</small></figcaption></figure>`).join('');
  const data = JSON.stringify({ version: 1, saved: when.toISOString(), ua: navigator.userAgent, items: REC.items.map(({ img, ...rest }) => rest) }).replace(/</g, '\\u003c');
  const html = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Street Guide recording ${esc(when.toLocaleString())}</title>
<style>body{font:15px/1.4 system-ui,sans-serif;margin:16px;background:#111;color:#eee}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}figure{margin:0;background:#222;border-radius:8px;overflow:hidden;border:3px solid #222}figure.mark{border-color:#ff4d4d}figure.change{border-color:#ffd400}img{width:100%;display:block}figcaption{padding:8px}small{color:#aaa}</style></head>
<body><h1>Street Guide recording</h1><p>${esc(when.toLocaleString())} · ${REC.items.length} snapshots · ${REC.marks} marked mistakes (red border) · yellow border = instruction changed</p>
<div class="g">${cards}</div><script type="application/json" id="data">${data}</script></body></html>`;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([html], { type: 'text/html' }));
  a.download = `street-guide-recording-${when.getFullYear()}${String(when.getMonth() + 1).padStart(2, '0')}${String(when.getDate()).padStart(2, '0')}-${String(when.getHours()).padStart(2, '0')}${String(when.getMinutes()).padStart(2, '0')}.html`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  say('Recording saved.', { urgent: true, cooldown: 0 });
}
function recToggle(on) {
  REC.on = on;
  $('#recPanel').hidden = !on;
  if (on && !REC.items.length) REC.started = performance.now();
  recUI();
}

// ---------- UI wiring ----------
function modeLabel() { return { walk: 'Walk', crossing: 'Crossing', bus: 'Bus' }[S.mode]; }
function setMode(m, announce) {
  S.mode = m;
  for (const b of document.querySelectorAll('.modes button')) b.setAttribute('aria-checked', String(b.dataset.mode === m));
  $('#busPanel').hidden = m !== 'bus';
  S.light = { state: null, cand: null, count: 0 };
  S.zebra = { side: null, cand: null, count: 0 };
  saveSettings();
  if (announce) {
    Beep.init();
    const extra = m === 'crossing' ? ' Point the phone across the road at the crossing light.'
      : m === 'bus' ? (S.busRoute ? ` Looking for bus ${S.busRoute}.` : ' Type your bus number below.') : '';
    say(`${modeLabel()} mode.${extra}`, { urgent: true, cooldown: 0 });
  }
}

startBtn.addEventListener('click', () => (S.running ? (stop(), say('Guide off.', { urgent: true, cooldown: 0 })) : start()));
for (const b of document.querySelectorAll('.modes button')) b.addEventListener('click', () => setMode(b.dataset.mode, true));
$('#describe').addEventListener('click', describe);
$('#read').addEventListener('click', readText);
$('#busRoute').value = S.busRoute;
$('#busRoute').addEventListener('input', e => { S.busRoute = e.target.value.trim(); saveSettings(); });
$('#navForm').addEventListener('submit', e => { e.preventDefault(); const q = $('#dest').value.trim(); if (q) findPlaces(q); });
$('#whichWay').addEventListener('click', whichWay);
$('#repeat').addEventListener('click', () => { const N = S.nav; if (N) say(instruction(N.steps[N.idx] || N.steps.at(-1)), { urgent: true, cooldown: 0 }); });
$('#endRoute').addEventListener('click', () => endRoute());
const optVoice = $('#optVoice'), optBeeps = $('#optBeeps'), optRate = $('#optRate');
$('#optRecord').addEventListener('change', e => recToggle(e.target.checked));
$('#recMark').addEventListener('click', recMark);
$('#recSave').addEventListener('click', recSave);
$('#recClear').addEventListener('click', () => { REC.items = []; REC.marks = 0; REC.started = performance.now(); recUI(); say('Recording cleared.', { urgent: true, cooldown: 0 }); });
const optCarry = $('#optCarry');
optCarry.checked = !!S.carry;
optCarry.addEventListener('change', () => { S.carry = optCarry.checked; SELF = null; selfScore = 0; selfX = null; selfN = 0; saveSettings(); });
const optGpu = $('#optGpu');
optGpu.checked = S.gpu !== false;
optGpu.addEventListener('change', () => { S.gpu = optGpu.checked; saveSettings(); restartSeg(); });
const optHeight = $('#optHeight');
optHeight.value = S.height;
optHeight.addEventListener('change', () => { const v = +optHeight.value; if (v >= 100 && v <= 220) { S.height = v; saveSettings(); } });
optVoice.checked = S.voice; optBeeps.checked = S.beeps; optRate.value = S.rate;
optVoice.addEventListener('change', () => { S.voice = optVoice.checked; saveSettings(); });
optBeeps.addEventListener('change', () => { S.beeps = optBeeps.checked; saveSettings(); });
optRate.addEventListener('change', () => { S.rate = +optRate.value; saveSettings(); say('Speech speed changed', { urgent: true, cooldown: 0 }); });
setMode(S.mode, false);

// Expose a few internals for automated tests only.
window.__sg = { S, SEG, G, REC, recSave, analyse, lightColour, instruction, dist, bearing, castRays, decide, guide, guideText, resetGuide, learnSelf, fixWater };
}
