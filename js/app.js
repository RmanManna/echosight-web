// EchoSight web: main controller. Same pipeline as the iOS app:
// camera frame -> YOLOv8n -> bearing + size distance -> AlertEngine -> speech + direction cues,
// with the object tracker feeding "what's ahead", find mode and approaching-object detection,
// and a separate face pipeline (YuNet + SFace) for consent-based Familiar People.
import { AlertEngine, defaultAlertSettings, sizeTier } from './core/alertEngine.js';
import { DepthFusion, ObjectTracker, FindGuide, TextFinder, pathSummary } from './core/scene.js';
import { TextReader, readBanknote, colorName, brightnessSentence, CameraObstructionDetector } from './core/helpers.js';
import { parseCommand, matchLabel, COCO, HELP_TEXT } from './core/voiceCommand.js';
import { FamiliarMatcher, defaultMatchPolicy, decide, bestSimilarity, enrollmentSteps, judgeCapture } from './core/face.js';
import { Haptic, UNITS, capitalizedFirst, direction } from './core/geometry.js';
import { spokenName, withArticle, joinList } from './core/phrasebook.js';
import { Speech, Haptics } from './output.js';
import { FamiliarStore } from './familiar.js';
import { ocr, scanCodes, describeLocation, position, distanceMeters, bearingTo, Compass, FallDetector } from './services.js';

const $ = (s) => document.querySelector(s);
const now = () => performance.now() / 1000;

// ---------------- Settings ----------------

const DEFAULTS = {
  ...defaultAlertSettings(),
  speaksAutomatically: true, speaksDangersInQuietMode: true,
  sounds: true, vibration: true, screenReader: false, rate: 1.0, voiceName: '',
  showBoxes: true, theme: 'auto', preferGPU: true,
  fallDetection: false, helperPhone: '',
  familiarEnabled: false, places: [],
};
let settings;
try { settings = { ...DEFAULTS, ...JSON.parse(localStorage.getItem('echosight-settings') || '{}') }; } catch { settings = { ...DEFAULTS }; }
const save = () => { try { localStorage.setItem('echosight-settings', JSON.stringify(settings)); } catch { /* private mode */ } };

function alertSettings() {
  const { warnDistance, urgentDistance, repeatInterval, minimumConfidence, verbosity, unit, pace, language } = settings;
  return { warnDistance, urgentDistance, repeatInterval, minimumConfidence, verbosity, unit, pace, language };
}

// ---------------- State ----------------

const speech = new Speech();
const haptics = new Haptics();
const engine = new AlertEngine(alertSettings());
const tracker = new ObjectTracker(settings.minimumConfidence);
const fusion = new DepthFusion();
const obstruction = new CameraObstructionDetector();

const state = {
  started: false, guiding: false,
  objects: [], tracks: [], stats: null, detectorBusy: false, detectorReady: false,
  frameId: 0, fps: 0, inferMs: 0, frameTimes: [], backend: '', faceBackend: '',
  find: null, findText: null, beaconTimer: null, nav: null,
  faces: [], faceBusy: false, faceReady: false, faceMs: 0, lastFaceSent: 0, familiar: { people: [], policy: null },
  enrolling: null, testingFaces: false, lastObstructionCheck: 0, fallPending: null,
  readChunks: [], readIndex: 0, readPaused: false, readMode: 'short',
};
let matcher = new FamiliarMatcher(defaultMatchPolicy(), {});

const video = $('#video');
const overlay = $('#overlay');
const octx = overlay.getContext('2d');

// ---------------- Workers ----------------

const detector = new Worker(new URL('./workers/detector.worker.js', import.meta.url), { type: 'module' });
let faceWorker = null;

function loadDetector() {
  return new Promise((resolve, reject) => {
    detector.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'ready') { state.backend = m.backend; state.detectorReady = true; detector.onmessage = onDetection; resolve(m); }
      else if (m.type === 'error') reject(new Error(m.message));
    };
    detector.postMessage({ type: 'init', modelURL: new URL('../models/yolov8n.onnx', import.meta.url).href, preferGPU: settings.preferGPU });
  });
}

function loadFaces() {
  if (faceWorker) return state.faceReadyPromise;
  faceWorker = new Worker(new URL('./workers/face.worker.js', import.meta.url), { type: 'module' });
  state.faceReadyPromise = new Promise((resolve, reject) => {
    faceWorker.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'ready') { state.faceBackend = m.backend; state.faceReady = true; faceWorker.onmessage = onFaces; resolve(); }
      else if (m.type === 'error') { faceWorker = null; reject(new Error(m.message)); }
    };
    faceWorker.postMessage({ type: 'init', preferGPU: settings.preferGPU,
      yunetURL: new URL('../models/yunet.onnx', import.meta.url).href,
      sfaceURL: new URL('../models/sface.onnx', import.meta.url).href });
  });
  return state.faceReadyPromise;
}

// ---------------- Speaking ----------------

const saidEl = $('#said');
speech.live = $('#sr-live');
speech.onSpeak = (text, level) => {
  saidEl.textContent = text;
  saidEl.classList.toggle('urgent', level === 'urgent' && text.startsWith('Stop'));
};
function say(text, level = 'answer') { speech.say(text, level); }

function applyOutputSettings() {
  speech.language = settings.language;
  speech.rate = settings.rate;
  speech.voiceName = settings.voiceName;
  speech.screenReaderMode = settings.screenReader;
  haptics.sounds = settings.sounds;
  haptics.vibration = settings.vibration;
  engine.settings = alertSettings();
  tracker.minimumConfidence = settings.minimumConfidence;
  const t = settings.theme;
  if (t === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.dataset.theme = t;
}

// ---------------- Camera ----------------

async function startCamera(facing = 'environment') {
  if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
  });
  video.srcObject = stream;
  await video.play();
  state.facing = facing;
  updateFOV();
}

function updateFOV() {
  const portrait = video.videoHeight >= video.videoWidth;
  // iPhone main camera in portrait: about 52° across, 66° tall (the iOS app's phone-camera values).
  fusion.hfov = portrait ? 52 : 66;
  fusion.vfov = portrait ? 66 : 52;
}

function grabCanvas(maxSide = 1600) {
  const k = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const c = document.createElement('canvas');
  c.width = Math.round(video.videoWidth * k); c.height = Math.round(video.videoHeight * k);
  c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
  return c;
}

// ---------------- Frame loop ----------------

async function pump() {
  if (!state.started) return;
  if (video.readyState >= 2 && state.detectorReady && !state.detectorBusy) {
    state.detectorBusy = true;
    try {
      const bitmap = await createImageBitmap(video);
      detector.postMessage({ type: 'frame', id: ++state.frameId, bitmap }, [bitmap]);
    } catch { state.detectorBusy = false; }
  }
  const wantFaces = state.faceReady && !state.faceBusy && (state.enrolling || state.testingFaces
    || (settings.familiarEnabled && state.familiar.people.length && state.guiding));
  const t = now();
  if (wantFaces && video.readyState >= 2 && t - state.lastFaceSent > (state.enrolling ? 0.15 : 0.35)) {
    state.faceBusy = true; state.lastFaceSent = t;
    try {
      const bitmap = await createImageBitmap(video);
      faceWorker.postMessage({ type: 'frame', bitmap, minimumSize: state.enrolling ? 0.1 : matcher.policy.minimumSize }, [bitmap]);
    } catch { state.faceBusy = false; }
  }
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(pump);
  else requestAnimationFrame(pump);
}

function onDetection(e) {
  const m = e.data;
  if (m.type === 'backend') { state.backend = m.backend; return; }
  if (m.type !== 'result') return;
  state.detectorBusy = false;
  const t = now();
  state.frameTimes.push(t);
  state.frameTimes = state.frameTimes.filter((x) => t - x < 2);
  state.fps = state.frameTimes.length / 2;
  state.inferMs = m.timing.infer;
  state.stats = m.stats;

  const objects = fusion.locate(m.detections);
  state.objects = objects;
  state.tracks = tracker.update(objects, t);

  // Covered camera, a couple of times a second.
  if (t - state.lastObstructionCheck >= 0.5) {
    state.lastObstructionCheck = t;
    const ev = obstruction.observe(m.stats.brightness, m.stats.spread, objects.filter((o) => o.confidence >= settings.minimumConfidence).length, t);
    const banner = $('#camera-banner');
    if (ev === 'obstructed') {
      banner.hidden = false;
      banner.textContent = 'The camera can\'t see. Is it covered?';
      if (state.guiding) { speech.say("I can't see. The camera may be covered or it's very dark.", 'urgent'); haptics.play(Haptic.wall); }
    } else if (ev === 'cleared') {
      banner.hidden = true;
      if (state.guiding) speech.say('I can see again.', 'normal');
    }
  }

  if (state.guiding) {
    const quiet = !settings.speaksAutomatically;
    const alert = engine.evaluate(objects, t, speech.canSpeak);
    if (alert) {
      if (alert.haptic) haptics.play(alert.haptic);
      if (!quiet || (alert.level === 'urgent' && settings.speaksDangersInQuietMode)) {
        speech.say(alert.message, alert.level === 'urgent' ? 'urgent' : 'normal');
      } else if (!alert.haptic) {
        haptics.play(Haptic.forAlert('info', direction(alert.bearing), null, settings.warnDistance));
      }
    }
  }
  if (state.find) stepFind(t);
  renderLanes();
  draw();
}

// ---------------- Lanes + overlay ----------------

function renderLanes() {
  const statuses = engine.zoneStatuses(state.objects);
  for (const s of statuses) {
    const el = $(`#lane-${s.zone}`);
    el.className = `lane ${s.level ?? ''}`;
    const v = el.querySelector('.lane-value');
    const text = s.distance == null ? 'Clear' : `${s.label ? capitalizedFirst(s.label) + ' ' : ''}${UNITS.short(settings.unit, s.distance)}`;
    if (v.textContent !== text) v.textContent = text;
    el.setAttribute('aria-label', `${s.zone}: ${s.distance == null ? 'clear' : text}${s.level === 'urgent' ? ', very close' : s.level === 'warning' ? ', close' : ''}`);
  }
}

function coverMap() {
  // The video is shown with object-fit: cover; map normalized coords to the overlay.
  const W = overlay.clientWidth, H = overlay.clientHeight;
  const vw = video.videoWidth || 1, vh = video.videoHeight || 1;
  const s = Math.max(W / vw, H / vh);
  const dw = vw * s, dh = vh * s;
  const ox = (W - dw) / 2, oy = (H - dh) / 2;
  const mirror = state.facing === 'user';
  return (b) => {
    const x = ox + b.x * dw, w = b.width * dw;
    return { x: mirror ? W - x - w : x, y: oy + b.y * dh, w, h: b.height * dh };
  };
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const W = overlay.clientWidth, H = overlay.clientHeight;
  if (overlay.width !== Math.round(W * dpr)) { overlay.width = Math.round(W * dpr); overlay.height = Math.round(H * dpr); }
  octx.setTransform(dpr, 0, 0, dpr, 0, 0);
  octx.clearRect(0, 0, W, H);
  if (!settings.showBoxes) return;
  const map = coverMap();
  const css = getComputedStyle(document.documentElement);
  octx.lineWidth = 3;
  octx.font = '600 14px -apple-system, system-ui, sans-serif';
  for (const o of state.objects) {
    if (o.confidence < settings.minimumConfidence) continue;
    const r = map(o.box);
    const big = sizeTier(o.label, o.box.width * o.box.height) >= 2;
    const level = o.distance != null && o.distance <= settings.urgentDistance && big ? 'urgent' : o.distance != null && o.distance <= settings.warnDistance && big ? 'warning' : 'accent';
    const color = css.getPropertyValue(level === 'accent' ? '--accent' : `--${level}`).trim() || '#63C7FF';
    octx.strokeStyle = color;
    octx.strokeRect(r.x, r.y, r.w, r.h);
    const label = `${spokenName(o.label)}${o.distance != null ? ' ' + UNITS.short(settings.unit, o.distance) : ''}`;
    const tw = octx.measureText(label).width + 10;
    octx.fillStyle = color;
    octx.fillRect(r.x, Math.max(0, r.y - 20), tw, 20);
    octx.fillStyle = '#000';
    octx.fillText(label, r.x + 5, Math.max(15, r.y - 5));
  }
  for (const f of state.faces) {
    const r = map(f.box);
    octx.strokeStyle = '#fff';
    octx.setLineDash([6, 4]);
    octx.strokeRect(r.x, r.y, r.w, r.h);
    octx.setLineDash([]);
    if (f.caption) {
      octx.fillStyle = 'rgba(0,0,0,.7)';
      const tw = octx.measureText(f.caption).width + 10;
      octx.fillRect(r.x, r.y + r.h, tw, 20);
      octx.fillStyle = '#fff';
      octx.fillText(f.caption, r.x + 5, r.y + r.h + 15);
    }
  }
}

// ---------------- Guidance ----------------

function setGuiding(on, announce = true) {
  state.guiding = on;
  engine.reset();
  matcher.reset();
  const b = $('#guidance');
  b.setAttribute('aria-pressed', String(on));
  b.textContent = on ? 'Pause guidance' : 'Start guidance';
  updateChip();
  haptics.play(Haptic.acknowledge);
  if (announce) say(on ? (settings.speaksAutomatically ? 'Guidance on.' : 'Guidance on, in quiet mode. Vibrations and sounds for obstacles.') : 'Guidance paused.', 'urgent');
}

function updateChip() {
  const chip = $('#mode-chip');
  chip.className = 'chip' + (state.guiding ? (settings.speaksAutomatically ? ' on' : ' quiet') : '');
  chip.textContent = state.guiding ? (settings.speaksAutomatically ? 'Guiding' : 'Guiding · quiet') : 'Paused';
  const q = $('#quiet-btn');
  q.setAttribute('aria-pressed', String(!settings.speaksAutomatically));
}

function setNarration(automatic) {
  settings.speaksAutomatically = automatic;
  save(); updateChip();
  if (automatic) say("Quiet mode off. I'll tell you about important things as they come up.");
  else say(`Quiet mode on. Sounds and vibrations for obstacles; I'll only talk when you ask.${settings.speaksDangersInQuietMode ? " I'll still say real dangers out loud." : ''}`);
}

// ---------------- Find ----------------

function startFind(label) {
  stopFind(false);
  state.find = new FindGuide(label, settings.unit);
  $('#find-banner').hidden = false;
  $('#find-banner').textContent = `Finding: ${spokenName(label)}. Say stop to end.`;
  say(`Looking for ${withArticle(label)}. Turn slowly.`);
  scheduleBeacon();
}

function stepFind(t) {
  const u = state.find.observe(state.tracks, t);
  if (u.kind === 'speak') speech.say(u.text, 'normal');
  else if (u.kind === 'lost') speech.say(u.text, 'normal');
  else if (u.kind === 'arrived') { speech.say(u.text, 'answer'); haptics.play(Haptic.acknowledge); stopFind(false); }
}

function scheduleBeacon() {
  clearTimeout(state.beaconTimer);
  if (!state.find) return;
  const g = state.find;
  if (g.bearing != null) haptics.beacon(g.bearing);
  state.beaconTimer = setTimeout(scheduleBeacon, (g.beaconInterval ?? 0.8) * 1000);
}

function stopFind(announce = true) {
  const had = state.find || state.findText || state.nav;
  state.find?.stop();
  state.find = null;
  clearTimeout(state.beaconTimer);
  if (state.findText) { clearTimeout(state.findText.timer); state.findText = null; }
  if (state.nav) { clearInterval(state.nav.timer); state.nav = null; }
  $('#find-banner').hidden = true;
  if (announce) say(had ? 'Stopped.' : 'Nothing to stop.');
}

async function startFindText(query) {
  stopFind(false);
  const job = { query, timer: null, started: now(), lastSaid: 0 };
  state.findText = job;
  $('#find-banner').hidden = false;
  $('#find-banner').textContent = `Looking for text: "${query}". Say stop to end.`;
  say(`Looking for text that says ${query}. Move the camera slowly.`);
  const loop = async () => {
    if (state.findText !== job) return;
    try {
      const lines = await ocr(grabCanvas(1280));
      if (state.findText !== job) return;
      const hit = TextFinder.match(lines, query);
      if (hit) {
        speech.say(TextFinder.phrase(hit), 'answer');
        haptics.play(Haptic.beacon(((hit.box.x + hit.box.width / 2) - 0.5) * 60));
        if (Math.abs(hit.box.x + hit.box.width / 2 - 0.5) < 0.15) { stopFind(false); return; }
      } else if (now() - job.lastSaid > 8) {
        job.lastSaid = now();
        speech.say(`I don't see "${query}" yet.`, 'normal');
      }
    } catch { /* keep trying */ }
    if (now() - job.started > 90) { say("I couldn't find that text. Stopping."); stopFind(false); return; }
    job.timer = setTimeout(loop, 600);
  };
  loop();
}

// ---------------- Reading ----------------

async function readNow(mode = state.readMode, { speakResult = true } = {}) {
  $('#read-status').textContent = 'Reading…';
  speech.say('Reading.', 'answer', { remember: false });
  const canvas = grabCanvas(mode === 'page' ? 2000 : 1400);
  let lines = [];
  try { lines = await ocr(canvas); } catch (e) { say("Reading isn't available right now."); return null; }
  const picked = mode === 'short' ? TextReader.shortText(lines) : TextReader.ordered(lines);
  const a = TextReader.assess(picked, state.stats?.brightness);
  const textEl = $('#read-text');
  textEl.textContent = '';
  if (a.quality === 'good' || a.quality === 'uncertain') {
    const body = a.lines.map((l) => l.text).join(mode === 'page' ? ' ' : '. ');
    state.readChunks = mode === 'page' ? TextReader.chunks(body) : [TextReader.spoken(a)];
    state.readIndex = 0;
    state.readPaused = false;
    for (const c of state.readChunks) { const s = document.createElement('span'); s.textContent = c + ' '; textEl.append(s); }
    $('#read-status').textContent = `${a.lines.length} line${a.lines.length === 1 ? '' : 's'} found.${a.cutOff ? ` Some text may be cut off at the ${a.cutOff}.` : ''}`;
    if (speakResult) {
      if (mode === 'page') { if (a.quality === 'uncertain') say("I'm not sure about some of this."); speakChunk(); }
      else say(TextReader.spoken(a));
    }
  } else {
    state.readChunks = [];
    $('#read-status').textContent = TextReader.spoken(a);
    if (speakResult) say(TextReader.spoken(a));
  }
  return { lines, assessment: a };
}

function speakChunk() {
  const spans = [...$('#read-text').children];
  spans.forEach((s, i) => { s.innerHTML = ''; s.textContent = state.readChunks[i] + ' '; });
  if (state.readIndex >= state.readChunks.length) { $('#read-status').textContent = 'Done.'; return; }
  const i = state.readIndex;
  const mark = document.createElement('mark');
  mark.textContent = state.readChunks[i];
  spans[i]?.replaceChildren(mark, ' ');
  speech.say(state.readChunks[i], 'answer', { onEnd: () => {
    if (state.readPaused || state.readIndex !== i) return;
    state.readIndex++;
    speakChunk();
  } });
}

// ---------------- Faces ----------------

function onFaces(e) {
  const m = e.data;
  if (m.type !== 'result') return;
  state.faceBusy = false;
  state.faceMs = m.ms;
  const t = now();
  const people = state.familiar.people;
  const observations = m.faces.map((f) => {
    const similarities = {};
    if (f.embedding) for (const p of people) {
      const s = bestSimilarity(f.embedding, p.samples);
      if (s != null) similarities[p.id] = s;
    }
    return { ...f, similarities };
  });
  // Faces drawn on screen; captions only when testing or enrolling (never shown to bystanders otherwise).
  state.faces = observations.map((f) => {
    let caption = '';
    if (state.testingFaces) {
      const d = decide(f, matcher.policy);
      const name = d.id ? people.find((p) => p.id === d.id)?.name : '';
      caption = { candidate: `${name} ${d.similarity?.toFixed(2)}`, unknown: `Unknown ${d.similarity?.toFixed(2) ?? ''}`, ambiguous: 'Unsure (two people)',
        tooSmall: 'Too far', tooBlurryOrAngled: 'Blurry / turned', noOneEnrolled: 'No one saved' }[d.kind];
    }
    return { box: f.box, caption };
  });
  if (state.enrolling) { enrollFrame(m); return; }
  if (state.testingFaces) renderTest(observations);
  if (state.guiding && settings.familiarEnabled && people.length) {
    const ev = matcher.observe(observations.map(({ quality, size, similarities }) => ({ quality, size, similarities })), t);
    if (ev) { speech.say(ev.spoken, 'normal'); haptics.play(Haptic.acknowledge); }
  }
  state.lastFaces = { at: t, observations };
}

async function whoIsHere() {
  if (!state.familiar.people.length) { say('No one is saved in Familiar People yet. A helper can add people in Settings.'); return; }
  say('Looking for familiar faces.');
  try { await loadFaces(); } catch { say("Face recognition couldn't start on this device."); return; }
  const before = state.testingFaces;
  state.testingFaces = true;
  const seen = {};
  const started = now();
  await new Promise((resolve) => {
    const tick = () => {
      const obs = state.lastFaces?.at > started ? state.lastFaces.observations : [];
      for (const f of obs) {
        const d = decide(f, matcher.policy);
        if (d.kind === 'candidate') (seen[d.id] ??= []).push(d.similarity);
      }
      if (now() - started > 3) resolve(); else setTimeout(tick, 350);
    };
    tick();
  });
  state.testingFaces = before;
  const names = Object.entries(seen)
    .filter(([, sims]) => sims.length >= 2 && sims.reduce((a, b) => a + b, 0) / sims.length >= matcher.policy.announceSimilarity)
    .map(([id]) => state.familiar.people.find((p) => p.id === id)?.name).filter(Boolean);
  const count = state.lastFaces?.observations?.length ?? 0;
  if (names.length) say(`Someone saved as ${joinList(names)} may be nearby.`);
  else if (count) say(`I see ${count === 1 ? 'a face' : `${count} faces`}, but I don't recognize ${count === 1 ? 'it' : 'them'} as anyone saved.`);
  else say("I don't see any faces. Point the phone toward the person.");
}

// ---------------- Commands ----------------

const SEATS = ['chair', 'couch', 'bench'];

async function run(cmd, raw = '') {
  if (!cmd) {
    // Free-form question: answer from what's in view when it names something we can look for.
    const q = raw.toLowerCase();
    if (/\b(sit|seat)\b/.test(q)) {
      const seat = state.objects.filter((o) => SEATS.includes(o.label) && o.confidence >= settings.minimumConfidence).sort((a, b) => (a.distance ?? 99) - (b.distance ?? 99))[0];
      return say(seat ? `Yes. ${engine.find(seat.label, state.objects)}` : "I don't see a chair, couch or bench right now.");
    }
    for (const word of q.split(/\s+/)) {
      const label = matchLabel(word.replace(/[^\p{L}]/gu, ''));
      if (label) return say(engine.find(label, state.objects));
    }
    return say("Sorry, I didn't catch that. Say, what can I say, to hear the commands.");
  }
  haptics.play(Haptic.acknowledge);
  const unit = settings.unit;
  switch (cmd.type) {
    case 'describe': return say(engine.describeScene(state.objects));
    case 'whatsAhead': return say(pathSummary(state.tracks, unit));
    case 'describeScene': {
      let s = engine.describeScene(state.objects);
      if (state.stats) s += ' ' + brightnessSentence(state.stats.brightness);
      say(s);
      try {
        const lines = TextReader.shortText(await ocr(grabCanvas(1200)), 2);
        if (lines.length) speech.say(`There's text that says: ${lines.map((l) => l.text).join('. ')}.`, 'normal');
      } catch { /* optional */ }
      return;
    }
    case 'find': return startFind(cmd.arg);
    case 'findUnknown': return say(`I can't recognize ${cmd.arg} yet. I can find things like chairs, tables, cups, bottles, people, phones, cars and bikes. To find a sign, say: find the ${cmd.arg} sign.`);
    case 'findText': return startFindText(cmd.arg.replace(/\bsign\b/, '').trim() || cmd.arg);
    case 'stop': speech.stop(); state.readPaused = true; return stopFind(true);
    case 'startGuidance': return setGuiding(true);
    case 'stopGuidance': return setGuiding(false);
    case 'narration': return setNarration(cmd.arg);
    case 'repeatLast': return say(speech.last || 'Nothing to repeat yet.');
    case 'help': return say(HELP_TEXT);
    case 'readText': openRead(); return readNow('short');
    case 'whatColor': {
      const c = state.stats?.center;
      return say(c ? `It looks ${colorName(...c)}. Colors can look different in dim or colored light.` : "I can't see right now.");
    }
    case 'howBright': return say(state.stats ? brightnessSentence(state.stats.brightness) : "I can't see right now.");
    case 'identifyMoney': {
      say('Hold the bill flat in front of the camera.');
      try { return say(readBanknote(await ocr(grabCanvas(1600)))); } catch { return say("I couldn't read that."); }
    }
    case 'scanCode': return scanLoop();
    case 'whereAmI':
      say('Finding where you are.');
      try { return say(await describeLocation()); } catch (e) { return say(e.message); }
    case 'rememberPlace': return rememberPlace(cmd.arg);
    case 'goToPlace': return goToPlace(cmd.arg);
    case 'listPlaces': return say(settings.places.length ? `Saved places: ${joinList(settings.places.map((p) => p.name))}.` : 'No places saved yet. Say remember this as, and a name.');
    case 'walkingDirections': return openDirections(cmd.arg);
    case 'battery': {
      if (navigator.getBattery) { const b = await navigator.getBattery(); return say(`Phone battery ${Math.round(b.level * 100)} percent${b.charging ? ', charging' : ''}.`); }
      return say("This browser doesn't share the battery level.");
    }
    case 'whoIsHere': return whoIsHere();
    case 'imOkay': if (state.fallPending) { clearTimeout(state.fallPending); state.fallPending = null; } return say("Okay. Glad you're alright.");
    case 'needHelp': return needHelp();
    case 'tutorial': return tutorial();
    default: return say("Sorry, I can't do that yet.");
  }
}

async function scanLoop() {
  say('Looking for a barcode or QR code. Hold it about a foot from the camera.');
  const started = now();
  while (now() - started < 20) {
    try {
      const codes = await scanCodes(grabCanvas(1280));
      if (codes.length) {
        const c = codes[0];
        haptics.play(Haptic.acknowledge);
        say(c.spoken);
        if (/^https?:/i.test(c.payload)) saidEl.innerHTML = `${c.spoken.replace(/</g, '&lt;')} <a href="${encodeURI(c.payload)}" target="_blank" rel="noopener">Open link</a>`;
        return;
      }
    } catch (e) { return say("Code scanning isn't available in this browser."); }
    await new Promise((r) => setTimeout(r, 300));
  }
  say("I didn't find a code. Try moving it closer or farther, with more light.");
}

async function rememberPlace(name) {
  say('Getting your position.');
  try {
    const c = await position();
    settings.places = settings.places.filter((p) => p.name !== name).concat({ name, lat: c.latitude, lon: c.longitude, acc: c.accuracy });
    save(); renderPlaces();
    haptics.play(Haptic.acknowledge);
    say(`Remembered this spot as ${name}.${c.accuracy > 25 ? ` GPS is only accurate to about ${Math.round(c.accuracy)} meters here.` : ''}`);
  } catch (e) { say(e.message); }
}

async function goToPlace(name) {
  const place = settings.places.find((p) => p.name === name) ?? settings.places.find((p) => p.name.includes(name) || name.includes(p.name));
  if (!place) return say(`I don't have a place called ${name}. ${settings.places.length ? `Saved places: ${joinList(settings.places.map((p) => p.name))}.` : ''}`);
  stopFind(false);
  await Compass.start();
  say(`Guiding you to ${place.name}.`);
  $('#find-banner').hidden = false;
  $('#find-banner').textContent = `Going to: ${place.name}. Say stop to end.`;
  const nav = { timer: null };
  state.nav = nav;
  const update = async () => {
    try {
      const c = await position(8000);
      if (state.nav !== nav) return;
      const here = { lat: c.latitude, lon: c.longitude };
      const d = distanceMeters(here, place);
      if (d <= Math.max(8, c.accuracy)) { say(`You're near ${place.name}.`); haptics.play(Haptic.acknowledge); stopFind(false); return; }
      const target = bearingTo(here, place);
      let where = '';
      if (Compass.heading != null) {
        const rel = ((target - Compass.heading + 540) % 360) - 180;
        where = Math.abs(rel) <= 20 ? 'straight ahead' : Math.abs(rel) <= 60 ? `slightly to your ${rel < 0 ? 'left' : 'right'}` : Math.abs(rel) <= 135 ? `to your ${rel < 0 ? 'left' : 'right'}` : 'behind you';
        haptics.beacon(Math.max(-60, Math.min(60, rel)));
      } else {
        where = `to the ${['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest'][Math.round(target / 45) % 8]}`;
      }
      speech.say(`${capitalizedFirst(place.name)}, ${UNITS.spoken(settings.unit, d)}, ${where}.`, 'normal');
    } catch (e) { speech.say(e.message, 'normal'); }
  };
  update();
  nav.timer = setInterval(update, 6000);
}

function openDirections(dest) {
  const isApple = /iPhone|iPad|Macintosh/.test(navigator.userAgent);
  const url = isApple ? `https://maps.apple.com/?daddr=${encodeURIComponent(dest)}&dirflg=w` : `https://www.google.com/maps/dir/?api=1&destination=${encodeURIComponent(dest)}&travelmode=walking`;
  say(`Opening walking directions to ${dest} in your maps app.`);
  setTimeout(() => window.open(url, '_blank', 'noopener'), 900);
}

async function needHelp() {
  if (!settings.helperPhone) return say('No helper phone number is set. Add one in Settings, under Safety.');
  let where = '';
  try { const c = await position(6000); where = ` My location: https://maps.apple.com/?ll=${c.latitude},${c.longitude}`; } catch { /* no location */ }
  say('Opening a text to your helper. Press send.');
  location.href = `sms:${settings.helperPhone.replace(/[^\d+]/g, '')}${/iPhone|iPad/.test(navigator.userAgent) ? '&' : '?'}body=${encodeURIComponent('I need help.' + where)}`;
}

function onFall() {
  say('It looks like you fell. Are you okay? Say I\'m okay, or I need help.', 'urgent');
  haptics.play(Haptic.wall);
  clearTimeout(state.fallPending);
  state.fallPending = setTimeout(() => {
    state.fallPending = null;
    say('I didn\'t hear from you. Say, I need help, to text your helper.', 'urgent');
  }, 30000);
  listen();
}

// ---------------- Voice input ----------------

const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null;

function listen({ onText } = {}) {
  if (!Recognition) {
    say('Voice commands need Safari or Chrome. You can type a command below instead.');
    $('#type-input').focus();
    return;
  }
  try { recognizer?.abort(); } catch { /* ignore */ }
  speech.stop();
  haptics.tick();
  recognizer = new Recognition();
  recognizer.lang = settings.language === 'spanish' ? 'es-US' : 'en-US';
  recognizer.interimResults = false;
  recognizer.maxAlternatives = 1;
  const btn = $('#ask');
  btn.classList.add('listening');
  let heard = '';
  recognizer.onresult = (e) => { heard = e.results[0][0].transcript; };
  recognizer.onerror = (e) => { if (e.error === 'not-allowed') say('Microphone permission is off. Allow it in your browser settings.'); };
  recognizer.onend = () => {
    btn.classList.remove('listening');
    if (onText) return onText(heard);
    if (!heard) return;
    saidEl.textContent = `“${heard}”`;
    run(parseCommand(heard), heard);
  };
  recognizer.start();
}

// ---------------- Tutorial ----------------

async function tutorial() {
  const steps = [
    ['Welcome to EchoSight. This takes about three minutes. Say skip to move on, or stop the tutorial to end it.'],
    ['EchoSight watches three lanes: left, ahead and right. With headphones, sounds come from the side of the object. Here is something on your left.', Haptic.forAlert('warning', 'left', 1.5, 2.5)],
    ['Something ahead sounds in both ears.', Haptic.forAlert('warning', 'ahead', 1.5, 2.5)],
    ['Something on your right.', Haptic.forAlert('warning', 'right', 1.5, 2.5)],
    ['Four fast, strong pulses mean stop: something is very close.', Haptic.forAlert('urgent', 'ahead', 0.5, 2.5)],
    ['Two soft ticks mean I heard you.', Haptic.acknowledge],
    ["You can talk to me. Tap the Ask button and say, what's ahead.", null, 'whatsAhead'],
    ["Good. Now ask for everything around you: tap Ask and say, what's around me.", null, 'describe'],
    ['Other things you can say: find the chair, find the restroom sign, read this, who is here, where am I, quiet mode, and stop. Say, what can I say, any time to hear the full list.'],
    ["That's the tour. EchoSight is an aid, so keep using your cane or guide dog. Say tutorial any time to hear this again."],
  ];
  const sayAndWait = (t) => new Promise((res) => speech.say(t, 'answer', { onEnd: res }));
  const hear = () => new Promise((res) => listen({ onText: res }));
  for (const [text, pattern, want] of steps) {
    await sayAndWait(text);
    if (pattern) { haptics.play(pattern); await new Promise((r) => setTimeout(r, 1200)); }
    if (want && Recognition) {
      for (let tries = 0; tries < 3; tries++) {
        const heard = (await hear()).toLowerCase();
        if (/stop the tutorial|end the tutorial|quit/.test(heard)) return say('Tutorial ended.');
        if (/^(skip|next)/.test(heard.trim())) break;
        const cmd = parseCommand(heard);
        if (cmd?.type === want) { await run(cmd); await new Promise((r) => setTimeout(r, 2500)); break; }
        await sayAndWait(heard ? "That was a different command. Try again." : "I didn't hear anything. Try again.");
      }
    }
  }
}

// ---------------- Familiar People UI ----------------

async function loadFamiliar() {
  state.familiar = await FamiliarStore.load();
  matcher = new FamiliarMatcher({ ...defaultMatchPolicy(), ...(state.familiar.policy ?? {}) },
    Object.fromEntries(state.familiar.people.map((p) => [p.id, p.name])));
}
async function saveFamiliar() {
  await FamiliarStore.save(state.familiar.people, matcher.policy);
  matcher.names = Object.fromEntries(state.familiar.people.map((p) => [p.id, p.name]));
}

function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

function renderPeople() {
  const body = $('#people-body');
  const people = state.familiar.people;
  const p = matcher.policy;
  body.innerHTML = `
    <p class="hint">EchoSight can say “Someone saved as Mom may be nearby” when a saved person is in front of the camera. It never names anyone who hasn't been saved, and it's a guess, not a certainty.</p>
    <div class="callout">Faces are turned into numbers on this phone (no photos are kept) and stored encrypted in this browser only. Each person must agree before they're saved.</div>
    <label class="toggle"><input id="f-enabled" type="checkbox" ${settings.familiarEnabled ? 'checked' : ''}><span>Announce familiar people during guidance</span></label>
    <ul class="list">${people.map((x) => `<li><span>${esc(x.name)}<small>${x.samples.length} samples · saved ${new Date(x.consentAt).toLocaleDateString()}</small></span><button class="btn" type="button" data-del="${x.id}">Delete</button></li>`).join('') || '<li><span>No one saved yet.</span></li>'}</ul>
    <button class="btn btn-primary" type="button" id="f-add">Add a person…</button>
    <button class="btn" type="button" id="f-test" aria-pressed="${state.testingFaces}">${state.testingFaces ? 'Stop testing' : 'Test recognition (shows scores on the camera)'}</button>
    <div id="f-test-out" class="hint" role="status"></div>
    <label class="field"><span>Match threshold <output>${p.minimumSimilarity.toFixed(2)}</output> <small class="hint">(higher = fewer false matches, more misses)</small></span>
      <input id="f-thr" type="range" min="0.30" max="0.65" step="0.01" value="${p.minimumSimilarity}"></label>
    <p class="hint">Status: ${state.faceReady ? `face models loaded (${esc(state.faceBackend)})` : 'face models load when you add or test someone (about 39 MB, once)'}.</p>
    ${people.length ? '<button class="btn btn-danger" type="button" id="f-wipe">Delete everyone</button>' : ''}`;
  $('#f-enabled').onchange = (e) => { settings.familiarEnabled = e.target.checked; save(); if (e.target.checked) loadFaces().catch(() => {}); };
  $('#f-add').onclick = () => renderConsent();
  $('#f-test').onclick = async () => {
    if (!state.testingFaces) {
      $('#f-test-out').textContent = 'Loading face models…';
      try { await loadFaces(); } catch (e) { $('#f-test-out').textContent = `Couldn't start face recognition: ${e.message}`; return; }
    }
    state.testingFaces = !state.testingFaces;
    if (!state.testingFaces) state.faces = [];
    renderPeople();
  };
  $('#f-thr').oninput = (e) => {
    const v = Number(e.target.value);
    matcher.policy.minimumSimilarity = v;
    matcher.policy.announceSimilarity = Math.min(1, v + 0.06);
    e.target.previousElementSibling.querySelector('output').textContent = v.toFixed(2);
  };
  $('#f-thr').onchange = () => saveFamiliar();
  body.querySelectorAll('[data-del]').forEach((b) => b.onclick = async () => {
    state.familiar.people = people.filter((x) => x.id !== b.dataset.del);
    await saveFamiliar(); renderPeople();
  });
  $('#f-wipe')?.addEventListener('click', async () => {
    if (!confirm('Delete everyone saved in Familiar People?')) return;
    state.familiar.people = []; await FamiliarStore.wipe(); await saveFamiliar(); renderPeople();
  });
}

function renderTest(obs) {
  const out = $('#f-test-out');
  if (!out) return;
  if (!obs.length) { out.textContent = 'No face in view.'; return; }
  out.textContent = obs.map((f, i) => {
    const d = decide(f, matcher.policy);
    const name = d.id ? state.familiar.people.find((p) => p.id === d.id)?.name : '';
    return `Face ${i + 1}: ${d.kind === 'candidate' ? `${name} (${d.similarity.toFixed(2)})` : d.kind}${d.kind !== 'candidate' && d.similarity != null ? ` (${d.similarity.toFixed(2)})` : ''}, quality ${f.quality.toFixed(2)}`;
  }).join(' · ');
}

function renderConsent() {
  const body = $('#people-body');
  body.innerHTML = `
    <h3>Before you start</h3>
    <div class="callout warn">Ask the person. Read this to them: “EchoSight will save a description of your face as numbers on this phone so it can tell ${'<span id="c-owner">the owner</span>'} you may be nearby. No photo is kept. You can ask for it to be deleted at any time.”</div>
    <label class="field"><span>Their name, as it should be spoken</span><input id="c-name" type="text" placeholder="Mom" autocomplete="off"></label>
    <label class="toggle"><input id="c-glasses" type="checkbox"><span>They wear glasses</span></label>
    <label class="toggle"><input id="c-consent" type="checkbox"><span>They agreed to be saved</span></label>
    <div class="sheet-actions"><button class="btn" type="button" id="c-back">Back</button><button class="btn btn-primary" type="button" id="c-go">Start capturing</button></div>`;
  $('#c-back').onclick = renderPeople;
  $('#c-go').onclick = async () => {
    const name = $('#c-name').value.trim();
    if (!name) return $('#c-name').focus();
    if (!$('#c-consent').checked) { say('They need to agree before they can be saved.'); return $('#c-consent').focus(); }
    body.innerHTML = '<p class="hint" role="status">Loading face models (about 39 MB the first time)…</p>';
    try { await loadFaces(); } catch (e) { body.innerHTML = `<p class="callout warn">Face recognition couldn't start: ${esc(e.message)}</p>`; return; }
    startEnroll(name, $('#c-glasses')?.checked ?? false);
  };
}

function startEnroll(name, glasses) {
  const steps = enrollmentSteps(glasses);
  state.enrolling = { name, steps, index: 0, samples: [], lastProblem: '', lastProblemAt: 0, good: 0 };
  const body = $('#people-body');
  body.innerHTML = `
    <p class="hint">Point the camera at ${esc(name)}'s face, about an arm's length away, in good light.</p>
    <p class="enroll-step" id="e-step" role="status" aria-live="polite"></p>
    <div class="meter" aria-hidden="true"><div id="e-meter"></div></div>
    <p class="hint" id="e-problem" role="status" aria-live="polite"></p>
    <div class="sheet-actions"><button class="btn" type="button" id="e-cancel">Cancel</button></div>`;
  $('#e-cancel').onclick = () => { state.enrolling = null; state.faces = []; renderPeople(); };
  showEnrollStep();
}

function showEnrollStep() {
  const en = state.enrolling;
  const step = en.steps[en.index];
  $('#e-step').textContent = `${en.index + 1} of ${en.steps.length}: ${step.prompt}`;
  $('#e-meter').style.width = `${(en.index / en.steps.length) * 100}%`;
  speech.say(step.prompt, 'answer');
}

function enrollFrame(m) {
  const en = state.enrolling;
  if (!en) return;
  const step = en.steps[en.index];
  const f = m.faces[0];
  const c = { faces: m.faces.length, quality: f?.quality ?? 0, size: f?.size ?? 0, brightness: m.brightness,
    yaw: f?.yaw ?? NaN, pitch: f?.pitch ?? NaN, alignmentResidual: f?.residual ?? null };
  const t = now();
  if (t < (en.pauseUntil ?? 0)) return; // give them a moment to change pose
  const problem = judgeCapture(c, step, en.name);
  if (problem || !f.embedding) {
    en.good = 0;
    const p = problem ?? 'Move a little closer.';
    $('#e-problem').textContent = p;
    // Speak a problem once, and again only if it persists, so the helper isn't flooded.
    if (t - en.lastProblemAt > 4 || (p !== en.lastProblem && t - en.lastProblemAt > 1.5)) {
      en.lastProblem = p; en.lastProblemAt = t;
      speech.say(p, 'normal');
    }
    return;
  }
  // Two good frames in a row, to avoid catching a blink or motion blur.
  if (++en.good < 2) return;
  en.good = 0;
  en.samples.push(f.embedding);
  haptics.play(Haptic.acknowledge);
  $('#e-problem').textContent = 'Got it.';
  en.index++;
  if (en.index < en.steps.length) { en.pauseUntil = t + 1.6; en.lastProblemAt = t + 1.6; showEnrollStep(); return; }
  finishEnroll(en);
}

async function finishEnroll(en) {
  state.enrolling = null;
  state.faces = [];
  const person = { id: crypto.randomUUID(), name: en.name, consentAt: Date.now(), samples: en.samples };
  // Warn if this person looks too much like someone already saved.
  const clash = state.familiar.people.map((p) => ({ p, s: Math.max(...en.samples.map((e) => bestSimilarity(e, p.samples) ?? -1)) }))
    .filter((x) => x.s > matcher.policy.minimumSimilarity + 0.1);
  state.familiar.people.push(person);
  await saveFamiliar();
  say(`${en.name} is saved.${clash.length ? ` Note: they look similar to ${clash.map((x) => x.p.name).join(' and ')}, so I may mix them up.` : ''}`);
  if (!settings.familiarEnabled) { settings.familiarEnabled = true; save(); }
  renderPeople();
}

// ---------------- Other sheets ----------------

function openRead() { const d = $('#read-dialog'); if (!d.open) d.showModal(); }

function renderPlaces() {
  const ul = $('#place-list');
  ul.innerHTML = settings.places.map((p, i) => `<li><span>${esc(p.name)}</span><button class="btn" type="button" data-go="${i}">Go</button><button class="btn" type="button" data-rm="${i}" aria-label="Delete ${esc(p.name)}">Delete</button></li>`).join('');
  ul.querySelectorAll('[data-go]').forEach((b) => b.onclick = () => { $('#places-dialog').close(); goToPlace(settings.places[b.dataset.go].name); });
  ul.querySelectorAll('[data-rm]').forEach((b) => b.onclick = () => { settings.places.splice(Number(b.dataset.rm), 1); save(); renderPlaces(); });
}

function renderFind() {
  const common = ['chair', 'dining table', 'couch', 'bed', 'toilet', 'sink', 'refrigerator', 'door', 'person', 'cup', 'bottle', 'cell phone', 'laptop', 'tv', 'backpack', 'handbag', 'book', 'keyboard', 'bench', 'car', 'bicycle', 'traffic light', 'stop sign', 'dog', 'cat'];
  $('#find-chips').innerHTML = common.filter((l) => COCO.includes(l)).map((l) => `<button type="button" data-label="${l}">${spokenName(l)}</button>`).join('');
  $('#find-chips').querySelectorAll('button').forEach((b) => b.onclick = () => { $('#find-dialog').close(); startFind(b.dataset.label); });
}

function renderPerf() {
  const rows = [
    ['Detection', state.backend || '—'], ['Frames per second', state.fps.toFixed(1)], ['Model time', `${state.inferMs.toFixed(0)} ms`],
    ['Faces', state.faceReady ? `${state.faceBackend}, ${state.faceMs.toFixed(0)} ms` : 'not loaded'],
    ['Cross-origin isolated', String(self.crossOriginIsolated)], ['Camera', `${video.videoWidth}×${video.videoHeight}`],
  ];
  $('#perf').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('');
}

function bindSettings() {
  const bind = (id, key, { num = false, out, fmt = (v) => v, after } = {}) => {
    const el = $(id);
    const isBox = el.type === 'checkbox';
    if (isBox) el.checked = !!settings[key]; else el.value = settings[key];
    const show = () => out && ($(out).textContent = fmt(settings[key]));
    show();
    el.addEventListener(isBox ? 'change' : 'input', () => {
      settings[key] = isBox ? el.checked : num ? Number(el.value) : el.value;
      show(); save(); applyOutputSettings(); after?.();
    });
  };
  const dist = (v) => UNITS.short(settings.unit, v);
  bind('#s-verbosity', 'verbosity');
  bind('#s-pace', 'pace');
  bind('#s-warn', 'warnDistance', { num: true, out: '#o-warn', fmt: dist });
  bind('#s-urgent', 'urgentDistance', { num: true, out: '#o-urgent', fmt: dist });
  bind('#s-unit', 'unit', { after: () => { $('#o-warn').textContent = dist(settings.warnDistance); $('#o-urgent').textContent = dist(settings.urgentDistance); } });
  bind('#s-language', 'language');
  bind('#s-dangers', 'speaksDangersInQuietMode');
  bind('#s-rate', 'rate', { num: true, out: '#o-rate', fmt: (v) => `${Number(v).toFixed(1)}×` });
  bind('#s-sounds', 'sounds');
  bind('#s-vibration', 'vibration');
  bind('#s-sr', 'screenReader');
  bind('#s-boxes', 'showBoxes');
  bind('#s-theme', 'theme');
  bind('#s-gpu', 'preferGPU');
  bind('#s-helper', 'helperPhone');
  bind('#s-fall', 'fallDetection', { after: async () => {
    if (settings.fallDetection) { const ok = await FallDetector.start(onFall); if (!ok) { settings.fallDetection = false; $('#s-fall').checked = false; save(); say('Motion access was not allowed.'); } }
    else FallDetector.enabled = false;
  } });
  $('#vib-note').textContent = haptics.canVibrate ? '' : "(this browser can't vibrate; iPhone browsers don't allow it, so use the direction sounds)";
  const fillVoices = () => {
    const sel = $('#s-voice');
    const lang = settings.language === 'spanish' ? 'es' : 'en';
    const voices = speechSynthesis.getVoices().filter((v) => v.lang?.startsWith(lang));
    sel.innerHTML = '<option value="">Automatic</option>' + voices.map((v) => `<option ${v.name === settings.voiceName ? 'selected' : ''}>${esc(v.name)}</option>`).join('');
  };
  fillVoices();
  speechSynthesis.onvoiceschanged = fillVoices;
  $('#s-voice').onchange = (e) => { settings.voiceName = e.target.value; save(); applyOutputSettings(); speech.say('This is my voice.', 'answer', { remember: false }); };
}

// ---------------- Wiring ----------------

function wire() {
  $('#guidance').onclick = () => setGuiding(!state.guiding);
  $('#ask').onclick = () => listen();
  $('#open-settings').onclick = () => { renderPerf(); $('#settings-dialog').showModal(); };
  document.querySelectorAll('[data-close]').forEach((b) => b.onclick = () => b.closest('dialog').close());
  $('#open-people').onclick = () => { $('#settings-dialog').close(); renderPeople(); $('#people-dialog').showModal(); };
  $('#people-dialog').addEventListener('close', () => { state.enrolling = null; state.testingFaces = false; state.faces = []; });
  document.querySelectorAll('.act').forEach((b) => b.onclick = () => {
    const c = b.dataset.cmd;
    if (c === 'find') { renderFind(); $('#find-dialog').showModal(); return; }
    if (c === 'places') { renderPlaces(); $('#places-dialog').showModal(); return; }
    if (c === 'quiet') { setNarration(!settings.speaksAutomatically); return; }
    if (c === 'readText') { openRead(); return; }
    run({ type: c });
  });
  $('#type-form').onsubmit = (e) => {
    e.preventDefault();
    const text = $('#type-input').value.trim();
    if (!text) return;
    $('#type-input').value = '';
    run(parseCommand(text), text);
  };
  $('#find-text-go').onclick = () => { const q = $('#find-text').value.trim(); if (!q) return; $('#find-dialog').close(); startFindText(q); };
  // Reading
  document.querySelectorAll('#read-dialog .segmented button').forEach((b) => b.onclick = () => {
    state.readMode = b.dataset.mode;
    document.querySelectorAll('#read-dialog .segmented button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
  });
  $('#read-go').onclick = () => readNow(state.readMode);
  $('#read-pause').onclick = () => {
    if (!state.readChunks.length) return;
    state.readPaused = !state.readPaused;
    $('#read-pause').textContent = state.readPaused ? 'Resume' : 'Pause';
    if (state.readPaused) speech.stop(); else speakChunk();
  };
  $('#read-prev').onclick = () => { if (!state.readChunks.length) return; state.readIndex = Math.max(0, state.readIndex - 1); state.readPaused = false; speakChunk(); };
  $('#read-next').onclick = () => { if (!state.readChunks.length) return; state.readIndex = Math.min(state.readChunks.length - 1, state.readIndex + 1); state.readPaused = false; speakChunk(); };
  $('#read-close').onclick = () => { state.readPaused = true; speech.stop(); $('#read-dialog').close(); };
  // Places
  $('#place-save').onclick = () => { const n = $('#place-name').value.trim(); if (n) { rememberPlace(n); $('#place-name').value = ''; } };
  $('#dest-go').onclick = () => { const d = $('#dest').value.trim(); if (d) openDirections(d); };
  $('#reset-all').onclick = async () => {
    if (!confirm('Erase all EchoSight settings, saved places and saved people on this device?')) return;
    try { localStorage.clear(); } catch { /* ignore */ }
    await FamiliarStore.wipe();
    location.reload();
  };
  // Two-finger double tap anywhere toggles guidance (like the iOS VoiceOver magic tap).
  let lastTwo = 0;
  document.addEventListener('touchstart', (e) => {
    if (e.touches.length !== 2 || !state.started) return;
    const t = Date.now();
    if (t - lastTwo < 450) { setGuiding(!state.guiding); lastTwo = 0; } else lastTwo = t;
  }, { passive: true });
  // Space toggles guidance, Enter asks (keyboard users).
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('input, select, textarea, dialog')) return;
    if (e.key === ' ') { e.preventDefault(); setGuiding(!state.guiding); }
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden && state.guiding) speech.stop(); });
  setInterval(() => { if ($('#settings-dialog').open) renderPerf(); }, 1000);
}

// ---------------- Start ----------------

function setLoad(text, pct) {
  $('#load-status').textContent = text;
  if (pct != null) $('#load-bar').style.width = `${pct}%`;
}

async function start() {
  const btn = $('#start');
  btn.disabled = true;
  speech.unlock();
  haptics.unlock();
  try {
    setLoad('Turning on the camera…', 10);
    await startCamera();
  } catch (e) {
    btn.disabled = false;
    setLoad(e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow the camera for this site in your browser settings, then try again.' : `The camera couldn't start: ${e.message}`, 0);
    return;
  }
  try {
    setLoad('Loading the detection model…', 40);
    const m = await loadDetector();
    setLoad(`Ready (${m.backend}).`, 100);
  } catch (e) {
    btn.disabled = false;
    setLoad(`The detection model couldn't load: ${e.message}`, 0);
    return;
  }
  await loadFamiliar();
  if (settings.familiarEnabled && state.familiar.people.length) loadFaces().catch(() => {});
  if (settings.fallDetection) FallDetector.start(onFall);
  $('#welcome').hidden = true;
  $('#app').hidden = false;
  state.started = true;
  pump();
  const first = !localStorage.getItem('echosight-started');
  try { localStorage.setItem('echosight-started', '1'); } catch { /* ignore */ }
  setGuiding(true, false);
  say(first ? "EchoSight is on and guiding. Tap Ask, or say what can I say, for commands. The tutorial is under Tutorial." : 'EchoSight is on and guiding.');
}

applyOutputSettings();
bindSettings();
wire();
$('#start').onclick = start;

if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').then(() => {
    // The service worker adds the headers that unlock multi-threaded WebAssembly; it needs one reload.
    if (!self.crossOriginIsolated && navigator.serviceWorker.controller == null && !sessionStorage.getItem('coi-reloaded')) {
      sessionStorage.setItem('coi-reloaded', '1');
      navigator.serviceWorker.ready.then(() => location.reload());
    }
  }).catch(() => {});
}

export { run, state };
