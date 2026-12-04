// Reading (Tesseract OCR), barcodes, location, saved places, compass and fall detection.
import { describeCode } from './core/helpers.js';

const base = new URL('../', import.meta.url).href;

// ---------- Text recognition ----------

let ocrWorker = null, ocrLoading = null;
export async function ocr(canvas) {
  if (!ocrWorker) {
    ocrLoading ??= (async () => {
      const mod = await import('../vendor/tesseract/tesseract.esm.min.js');
      const createWorker = mod.createWorker ?? mod.default?.createWorker;
      ocrWorker = await createWorker('eng', 1, {
        workerPath: base + 'vendor/tesseract/worker.min.js',
        corePath: base + 'vendor/tesseract/core/',
        langPath: base + 'vendor/tesseract/lang/',
        gzip: true,
        workerBlobURL: false,
      });
    })();
    await ocrLoading;
  }
  const { data } = await ocrWorker.recognize(canvas, {}, { blocks: true });
  const W = canvas.width, H = canvas.height;
  const lines = [];
  for (const block of data.blocks ?? []) {
    for (const para of block.paragraphs ?? []) {
      for (const line of para.lines ?? []) {
        const text = line.text.replace(/\s+/g, ' ').trim();
        if (!text || !/[\p{L}\p{N}]/u.test(text)) continue;
        const b = line.bbox;
        lines.push({ text, confidence: line.confidence / 100, box: { x: b.x0 / W, y: b.y0 / H, width: (b.x1 - b.x0) / W, height: (b.y1 - b.y0) / H } });
      }
    }
  }
  return lines;
}

// ---------- Barcodes ----------

let detector = null;
export async function scanCodes(canvas) {
  if (!detector) {
    let BD = window.BarcodeDetector;
    if (BD) {
      try { const f = await BD.getSupportedFormats(); if (!f?.length) BD = null; } catch { BD = null; }
    }
    if (!BD) BD = (await import('../vendor/barcode/barcode-detector.js')).BarcodeDetector;
    detector = new BD();
  }
  const codes = await detector.detect(canvas);
  return codes.map((c) => ({ payload: c.rawValue, format: c.format, spoken: describeCode(c.rawValue, c.format) }));
}

// ---------- Location ----------

export function position(timeout = 15000) {
  return new Promise((resolve, reject) => {
    if (!navigator.geolocation) return reject(new Error('Location is not available in this browser.'));
    navigator.geolocation.getCurrentPosition(
      (p) => resolve(p.coords),
      (e) => reject(new Error(e.code === 1 ? 'Location permission was denied.' : 'I could not get your location.')),
      { enableHighAccuracy: true, timeout, maximumAge: 5000 });
  });
}

/** "Where am I?": a street-level description. Needs the internet (as on iOS). */
export async function describeLocation() {
  const c = await position();
  try {
    const r = await fetch(`https://api.bigdatacloud.net/data/reverse-geocode-client?latitude=${c.latitude}&longitude=${c.longitude}&localityLanguage=en`);
    const j = await r.json();
    const place = [j.locality, j.city && j.city !== j.locality ? j.city : null, j.principalSubdivision].filter(Boolean).join(', ');
    const acc = c.accuracy > 60 ? ` Your location is only accurate to about ${Math.round(c.accuracy)} meters.` : '';
    return place ? `You're in ${place}.${acc}` : `You're at latitude ${c.latitude.toFixed(4)}, longitude ${c.longitude.toFixed(4)}.`;
  } catch {
    return `I couldn't look up the address. You're at latitude ${c.latitude.toFixed(4)}, longitude ${c.longitude.toFixed(4)}.`;
  }
}

export function distanceMeters(a, b) {
  const R = 6371000, toRad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * toRad, dLon = (b.lon - a.lon) * toRad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * toRad) * Math.cos(b.lat * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

export function bearingTo(a, b) {
  const toRad = Math.PI / 180;
  const y = Math.sin((b.lon - a.lon) * toRad) * Math.cos(b.lat * toRad);
  const x = Math.cos(a.lat * toRad) * Math.sin(b.lat * toRad) - Math.sin(a.lat * toRad) * Math.cos(b.lat * toRad) * Math.cos((b.lon - a.lon) * toRad);
  return (Math.atan2(y, x) / toRad + 360) % 360;
}

// ---------- Compass ----------

export const Compass = {
  heading: null,
  started: false,
  async start() {
    if (this.started) return true;
    try {
      if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
        if ((await DeviceOrientationEvent.requestPermission()) !== 'granted') return false;
      }
    } catch { return false; }
    const handler = (e) => {
      if (typeof e.webkitCompassHeading === 'number') this.heading = e.webkitCompassHeading;
      else if (e.absolute && e.alpha != null) this.heading = (360 - e.alpha) % 360;
    };
    window.addEventListener('deviceorientationabsolute', handler);
    window.addEventListener('deviceorientation', handler);
    this.started = true;
    return true;
  },
};

// ---------- Fall detection ----------

/** A hard impact (> 2.5 g) followed by ~2 s of stillness. Calls onFall once per event. */
export const FallDetector = {
  enabled: false,
  async start(onFall) {
    try {
      if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
        if ((await DeviceMotionEvent.requestPermission()) !== 'granted') return false;
      }
    } catch { return false; }
    let impactAt = 0, stillSince = 0, last = 0;
    window.addEventListener('devicemotion', (e) => {
      if (!this.enabled) return;
      const a = e.accelerationIncludingGravity;
      if (!a || a.x == null) return;
      const g = Math.hypot(a.x, a.y, a.z) / 9.81;
      const now = performance.now();
      if (g > 2.5) { impactAt = now; stillSince = 0; return; }
      if (impactAt && now - impactAt < 6000) {
        if (Math.abs(g - 1) < 0.15) {
          stillSince ||= now;
          if (now - stillSince > 2000 && now - last > 60000) { last = now; impactAt = 0; onFall(); }
        } else stillSince = 0;
      }
    });
    this.enabled = true;
    return true;
  },
};
