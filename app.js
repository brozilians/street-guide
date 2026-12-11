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
};

// Settings remembered on this phone
try {
  const saved = JSON.parse(localStorage.getItem('sg-settings') || '{}');
  Object.assign(S, pick(saved, ['voice', 'beeps', 'rate', 'busRoute', 'mode']));
} catch {}
function pick(o, keys) { const r = {}; for (const k of keys) if (k in o) r[k] = o[k]; return r; }
function saveSettings() {
  try { localStorage.setItem('sg-settings', JSON.stringify(pick(S, ['voice', 'beeps', 'rate', 'busRoute', 'mode']))); } catch {}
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
function say(text, { urgent = false, key = text, cooldown = 5000 } = {}) {
  const now = performance.now();
  if (S.spoken[key] && now - S.spoken[key] < cooldown) return false;
  const synth = window.speechSynthesis;
  if (!urgent && synth && (synth.speaking || synth.pending) && S.voice) return false;
  S.spoken[key] = now;
  text = cap(text);
  show(text);
  if (navigator.vibrate) navigator.vibrate(urgent ? [120, 60, 120] : 40);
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

// Beeps get faster and higher as the nearest obstacle in your path gets closer,
// and are panned left/right to where it is.
function beepTick() {
  if (!S.running) return;
  const c = S.closest;
  let wait = 400;
  if (c && S.beeps) {
    Beep.tone(400 + 700 * c.near, 0.07, (c.cx - 0.5) * 2);
    wait = 1100 - 900 * c.near;
  }
  clearTimeout(S.beepTimer);
  S.beepTimer = setTimeout(beepTick, wait);
}

// ---------- Camera + model ----------
async function start() {
  Beep.init();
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
    await keepAwake();
    S.running = true;
    startBtn.textContent = 'Stop';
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
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  S.stream = null;
  video.srcObject = null;
  S.wake?.release?.().catch(() => {});
  S.wake = null;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.textContent = 'Start';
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
    // Rough distance in metres, assuming the phone is held upright at chest height (~1.3 m)
    // with a ~60° vertical field of view, so the horizon sits mid-frame.
    let metres = null;
    const cutOff = y + h > H - 3; // runs off the bottom of the picture: it is right at your feet
    if (p.class === 'person' && y > 2 && !cutOff) metres = 1.47 / hn;          // people are ~1.7 m tall
    else if (!cutOff && bottom > 0.53 && p.class !== 'traffic light') metres = 1.3 / Math.tan(rad((bottom - 0.5) * 60)); // where it meets the ground
    let near;
    if (p.class === 'traffic light') near = 0; // never an obstacle
    else if (metres != null) near = Math.max(0, Math.min(1, 1 - (metres - 1) / 6));
    else if (cutOff) near = Math.max(0.7, Math.min(1, Math.max(hn, wn)));
    else near = Math.min(0.5, Math.max(hn, wn)); // above the horizon: can't judge, assume not close
    if (metres != null) metres = Math.max(1, Math.round(metres));
    const side = cx < 0.33 ? 'left' : cx > 0.67 ? 'right' : 'ahead';
    const inPath = x / W < 0.7 && (x + w) / W > 0.3;
    out.push({ cls: p.class, name, score: p.score, cx, near, side, inPath, metres, box: p.bbox });
  }
  return out;
}

function where(o) { return o.side === 'ahead' ? 'ahead' : `on your ${o.side}`; }

function process(preds) {
  const W = video.videoWidth, H = video.videoHeight;
  if (!W || !H) return;
  const objs = analyse(preds, W, H);
  S.objs = objs;

  const inPath = objs.filter(o => o.inPath && o.near > 0.3 && !(S.mode === 'bus' && o.cls === 'bus')).sort((a, b) => b.near - a.near);
  S.closest = inPath[0] || null;

  obstacleCues(objs, inPath);
  lightCue(objs);
  if (S.mode === 'crossing') zebraCue(W, H); else S.zebra.side = null;
  if (S.mode === 'bus') busCue(objs, W);
  draw(objs, W, H);
}

function obstacleCues(objs, inPath) {
  const now = performance.now();
  const top = inPath[0];
  if (top) {
    if (top.near > 0.65) {
      const vehicle = VEHICLES.has(top.cls) && top.cls !== 'bicycle';
      say(vehicle ? `Stop. ${top.name} right in front` : `${top.name} very close, ${where(top)}`,
        { urgent: true, key: 'close:' + top.cls, cooldown: 5000 });
    } else {
      const dist = top.metres ? `, about ${top.metres} metres` : '';
      say(`${top.name} ${where(top)}${dist}`, { key: `path:${top.cls}:${top.side}`, cooldown: 6000 });
    }
  }
  // Path clear: only announced after something was blocking it, and it has stayed clear for 2 s.
  const blocked = inPath.some(o => o.near > 0.35);
  if (blocked) { S.pathBlocked = true; S.clearSince = 0; }
  else if (S.pathBlocked) {
    if (!S.clearSince) S.clearSince = now;
    else if (now - S.clearSince > 2000) { S.pathBlocked = false; say('Path clear', { key: 'clear', cooldown: 6000 }); }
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
  if (!S.running) return say('Tap Start first.', { urgent: true, cooldown: 0 });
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
  if (!S.running) return say('Tap Start first.', { urgent: true, cooldown: 0 });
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
  say(parts.length ? 'I see ' + parts.join('; ') + '.'
    : 'Nothing recognised ahead. I cannot see holes, kerbs or poles, so keep using your cane.', { urgent: true, cooldown: 0 });
}

// ---------- Drawing (for sighted helpers testing it) ----------
function draw(objs, W, H) {
  if (overlay.width !== W) overlay.width = W;
  if (overlay.height !== H) overlay.height = H;
  octx.clearRect(0, 0, W, H);
  octx.lineWidth = Math.max(3, W / 200);
  octx.font = `bold ${Math.round(W / 28)}px sans-serif`;
  // Walking corridor
  octx.strokeStyle = 'rgba(255,212,0,.5)';
  octx.setLineDash([12, 10]);
  octx.strokeRect(W * 0.3, 0, W * 0.4, H);
  octx.setLineDash([]);
  for (const o of objs) {
    const [x, y, w, h] = o.box;
    let col = '#ffffff';
    if (o.cls === 'traffic light') col = o.colour === 'red' ? '#ff4d4d' : o.colour === 'green' ? '#3ddc84' : '#ffffff';
    else if (o.inPath && o.near > 0.65) col = '#ff4d4d';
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

async function askCompass() {
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission)
      await DeviceOrientationEvent.requestPermission();
  } catch {}
  const onOri = e => {
    if (typeof e.webkitCompassHeading === 'number') S.heading = e.webkitCompassHeading;
    else if (e.absolute && typeof e.alpha === 'number') S.heading = (360 - e.alpha) % 360;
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
  await askCompass();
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
optVoice.checked = S.voice; optBeeps.checked = S.beeps; optRate.value = S.rate;
optVoice.addEventListener('change', () => { S.voice = optVoice.checked; saveSettings(); });
optBeeps.addEventListener('change', () => { S.beeps = optBeeps.checked; saveSettings(); });
optRate.addEventListener('change', () => { S.rate = +optRate.value; saveSettings(); say('Speech speed changed', { urgent: true, cooldown: 0 }); });
setMode(S.mode, false);

// Expose a few internals for automated tests only.
window.__sg = { S, analyse, lightColour, instruction, dist, bearing };
}
