// Ports of Reading.swift (TextReader), EverydayHelpers.swift (BanknoteReader, CodeDescription),
// ColorNamer (Terrain.swift) and CameraObstruction.swift.
import { midX, maxX, maxY } from './geometry.js';

// ---------- Reading ----------

function rows(lines) {
  const out = [];
  for (const line of [...lines].sort((a, b) => (a.box.y + a.box.height / 2) - (b.box.y + b.box.height / 2))) {
    const lastRow = out[out.length - 1];
    const last = lastRow?.[lastRow.length - 1];
    const my = (l) => l.box.y + l.box.height / 2;
    if (last && Math.abs(my(last) - my(line)) < Math.min(last.box.height, line.box.height) * 0.5) lastRow.push(line);
    else out.push([line]);
  }
  return out;
}

function splitColumns(lines) {
  if (lines.length < 6) return null;
  for (const gutter of lines.map((l) => maxX(l.box)).sort((a, b) => a - b)) {
    const g = gutter + 0.001;
    if (lines.some((l) => l.box.x < g && maxX(l.box) > g)) continue;
    const left = lines.filter((l) => maxX(l.box) <= g), right = lines.filter((l) => l.box.x >= g);
    if (left.length < 3 || right.length < 3) continue;
    const wide = (side) => side.reduce((s, l) => s + l.box.width, 0) / side.length >= 0.25;
    if (wide(left) && wide(right)) return [left, right];
  }
  return null;
}

export const TextReader = {
  ordered(lines) {
    const cols = splitColumns(lines);
    if (cols) return [...TextReader.ordered(cols[0]), ...TextReader.ordered(cols[1])];
    return rows(lines).flatMap((r) => r.sort((a, b) => a.box.x - b.box.x));
  },
  shortText(lines, maxLines = 4) {
    if (!lines.length) return [];
    const tallest = Math.max(...lines.map((l) => l.box.height));
    return TextReader.ordered(lines.filter((l) => l.box.height >= tallest * 0.6)).slice(0, maxLines);
  },
  assess(lines, brightness) {
    const cleaned = lines.filter((l) => l.text.trim());
    if (!cleaned.length) return { quality: (brightness ?? 1) < 0.12 ? 'tooDark' : 'noText', lines: [] };
    const mean = cleaned.reduce((s, l) => s + l.confidence, 0) / cleaned.length;
    const margin = 0.02;
    let cutOff = null;
    if (cleaned.some((l) => l.box.x < margin)) cutOff = 'left';
    else if (cleaned.some((l) => maxX(l.box) > 1 - margin)) cutOff = 'right';
    else if (cleaned.some((l) => l.box.y < margin)) cutOff = 'top';
    else if (cleaned.some((l) => maxY(l.box) > 1 - margin)) cutOff = 'bottom';
    return { quality: mean < 0.5 ? 'uncertain' : 'good', lines: cleaned, cutOff };
  },
  spoken(a) {
    const body = a.lines.map((l) => l.text).join('. ');
    switch (a.quality) {
      case 'noText': return "I can't find any text. Hold it about a foot away, with some light on it, and try again.";
      case 'tooDark': return "It's too dark to read. Turn on a light or move closer to a window, then try again.";
      case 'uncertain': return `I'm not sure. It might say: ${body}. Try holding it steadier, or a little closer.`;
      default: {
        let s = `It says: ${body}`;
        if (a.cutOff) s += `. Some text may be cut off at the ${a.cutOff}. Move the phone back a little.`;
        return s;
      }
    }
  },
  chunks(text, maxLength = 240) {
    const sentences = [];
    let current = '';
    for (const ch of text.replace(/\n/g, ' ')) {
      current += ch;
      if ('.!?'.includes(ch)) { sentences.push(current); current = ''; }
    }
    sentences.push(current);
    const out = [];
    for (const s of sentences.map((x) => x.trim()).filter(Boolean)) {
      if (s.length <= maxLength) { out.push(s); continue; }
      let piece = '';
      for (const word of s.split(' ')) {
        if (piece.length + word.length + 1 > maxLength && piece) { out.push(piece); piece = ''; }
        piece += piece ? ' ' + word : word;
      }
      if (piece) out.push(piece);
    }
    return out;
  },
  aimHint(lines) {
    if (!lines.length) return null;
    const mid = (Math.min(...lines.map((l) => l.box.x)) + Math.max(...lines.map((l) => maxX(l.box)))) / 2;
    return mid < 0.35 ? 'Text to the left' : mid > 0.65 ? 'Text to the right' : 'Text ahead';
  },
};

// ---------- Money ----------

const NUMBER_WORDS = { one: 1, two: 2, five: 5, ten: 10, twenty: 20, fifty: 50, hundred: 100, 'two hundred': 200, 'five hundred': 500 };
const DENOMS = new Set([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]);
const CURRENCIES = { dollar: 'dollar', dollars: 'dollar', euro: 'euro', euros: 'euro', pound: 'pound', pounds: 'pound',
  yen: 'yen', rupee: 'rupee', rupees: 'rupee', peso: 'peso', pesos: 'peso', franc: 'franc', francs: 'franc' };

export function readBanknote(lines) {
  const values = new Set();
  let currency = null;
  const conf = [];
  for (const line of lines) {
    const lower = line.text.toLowerCase();
    const words = lower.split(/[^\p{L}\p{N}]+/u).filter(Boolean);
    for (const w of words) if (CURRENCIES[w]) { currency = CURRENCIES[w]; conf.push(line.confidence); }
    for (const [phrase, value] of Object.entries(NUMBER_WORDS)) {
      if (!lower.includes(phrase)) continue;
      if (words.includes(phrase) || lower.includes(` ${phrase} `) || lower.startsWith(phrase + ' ') || lower.endsWith(' ' + phrase) || lower === phrase) {
        values.add(value); conf.push(line.confidence);
      }
    }
    for (const w of words) if (/^\d+$/.test(w) && DENOMS.has(Number(w))) { values.add(Number(w)); conf.push(line.confidence); }
  }
  if (currency == null && values.size === 0) return "I don't see a banknote. Hold it flat, close to the camera, in good light.";
  if (values.size !== 1) return "I'm not sure. I can see money words but can't make out the amount. Flatten the note and try again.";
  const value = [...values][0];
  const unit = currency ?? 'dollar';
  const confident = conf.reduce((a, b) => a + b, 0) / Math.max(1, conf.length) >= 0.6;
  return confident
    ? `This may be a ${value} ${unit} bill. I'm fairly sure, but check it another way before relying on it.`
    : `It might be a ${value} ${unit} bill, but I'm not sure. Check it another way.`;
}

// ---------- Codes ----------

export function describeCode(payload, symbology) {
  const sym = symbology.toUpperCase();
  if (sym.includes('QR') || sym.includes('AZTEC') || sym.includes('DATA')) {
    if (/^https?:/i.test(payload)) {
      try {
        const u = new URL(payload);
        const path = u.pathname === '/' ? '' : u.pathname;
        return `A QR code with a web address: ${u.host}${path}. EchoSight doesn't open links automatically.`;
      } catch { /* fall through */ }
    }
    return `A QR code that says: ${payload}`;
  }
  const digits = /^\d+$/.test(payload);
  if (digits && (['EAN', 'UPC', 'GTIN', 'ITF'].some((s) => sym.includes(s)) || (payload.length >= 8 && payload.length <= 14))) {
    return `A product barcode, number ${payload.split('').join(' ')}.`;
  }
  const spelled = [...payload].map((c) => ({ '-': 'dash', ' ': 'space', '.': 'dot', '/': 'slash' }[c] ?? c)).join(' ');
  return `A barcode that reads: ${spelled}`;
}

// ---------- Color and light ----------

export function colorName(r, g, b) {
  const maxC = Math.max(r, g, b), minC = Math.min(r, g, b);
  const l = (maxC + minC) / 2, d = maxC - minC;
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
  if (l < 0.1) return 'black';
  if (s < 0.15) {
    if (l > 0.88) return 'white';
    return l > 0.6 ? 'light gray' : l < 0.3 ? 'dark gray' : 'gray';
  }
  let h;
  if (maxC === r) h = 60 * (((g - b) / d) % 6);
  else if (maxC === g) h = 60 * ((b - r) / d + 2);
  else h = 60 * ((r - g) / d + 4);
  if (h < 0) h += 360;
  let base;
  if (h < 15 || h >= 345) base = 'red';
  else if (h < 40) base = l < 0.4 ? 'brown' : 'orange';
  else if (h < 65) base = l < 0.35 ? 'olive' : 'yellow';
  else if (h < 160) base = 'green';
  else if (h < 195) base = 'teal';
  else if (h < 250) base = 'blue';
  else if (h < 290) base = 'purple';
  else base = 'pink';
  if (base === 'brown' || base === 'olive') return base;
  if (l > 0.72) return `light ${base}`;
  if (l < 0.28) return `dark ${base}`;
  return base;
}

export function brightnessSentence(luma) {
  if (luma < 0.06) return "It's very dark. The lights are probably off.";
  if (luma < 0.2) return "It's dim.";
  if (luma < 0.55) return "The lights look on. It's normally lit.";
  return "It's bright.";
}

// ---------- Covered camera ----------

export class CameraObstructionDetector {
  constructor() {
    this.policy = { darkBelow: 0.06, flatBelow: 0.03, holdSeconds: 3, clearSeconds: 1, maxGap: 2 };
    this.reset();
  }
  reset() { this.isObstructed = false; this.blindSince = null; this.seeingSince = null; this.lastSample = null; }
  /** -> 'obstructed' | 'cleared' | null */
  observe(brightness, spread, detections, now) {
    const p = this.policy;
    if (this.lastSample != null && now - this.lastSample > p.maxGap) { this.blindSince = null; this.seeingSince = null; }
    this.lastSample = now;
    const blind = detections === 0 && (brightness < p.darkBelow || spread < p.flatBelow);
    if (blind) {
      this.seeingSince = null;
      if (this.blindSince == null) this.blindSince = now;
      if (!this.isObstructed && now - this.blindSince >= p.holdSeconds) { this.isObstructed = true; return 'obstructed'; }
    } else {
      this.blindSince = null;
      if (this.seeingSince == null) this.seeingSince = now;
      if (this.isObstructed && now - this.seeingSince >= p.clearSeconds) { this.isObstructed = false; return 'cleared'; }
    }
    return null;
  }
}

export { midX };
