// Ports of DepthFusion (bearing + size distance), ObjectTracker, PathSummary, FindGuide, TextFinder.
import { iou, midX, midY, maxY, direction, UNITS, capitalizedFirst } from './geometry.js';
import { MOVERS } from './alertEngine.js';
import { withArticle, spokenName } from './phrasebook.js';

export const TYPICAL_HEIGHTS = {
  person: 1.7, bicycle: 1.0, car: 1.5, motorcycle: 1.1, bus: 3.0, truck: 3.0,
  'traffic light': 0.9, 'fire hydrant': 0.7, 'stop sign': 0.75, bench: 0.85, dog: 0.55,
  chair: 0.9, couch: 0.85, 'dining table': 0.75, 'potted plant': 0.6, bed: 0.6,
  toilet: 0.75, tv: 0.6, refrigerator: 1.75, suitcase: 0.65,
};

export class DepthFusion {
  /** Phone camera: 52° x 66° in portrait (same values the iOS app uses for the iPhone camera). */
  constructor(hfov = 52, vfov = 66) { this.hfov = hfov; this.vfov = vfov; }

  bearing(x) {
    const halfTan = Math.tan((this.hfov * Math.PI) / 360);
    return (Math.atan((x - 0.5) * 2 * halfTan) * 180) / Math.PI;
  }

  sizeEstimate(label, box) {
    const real = TYPICAL_HEIGHTS[label];
    if (!real || box.height <= 0.02) return null;
    if (!(box.y > 0.01 || maxY(box) < 0.99)) return null;
    const viewHeight = 2 * Math.tan((this.vfov * Math.PI) / 360);
    return real / (viewHeight * box.height);
  }

  locate(detections) {
    return detections.map((d) => {
      const distance = this.sizeEstimate(d.label, d.box);
      return { ...d, distance, distanceSource: distance != null ? 'sizeEstimate' : null, bearing: this.bearing(midX(d.box)) };
    });
  }
}

function slope(points) {
  if (points.length < 3) return null;
  const first = points[0], last = points[points.length - 1];
  if (last.t - first.t < 0.3) return null;
  const n = points.length;
  const mt = points.reduce((s, p) => s + p.t, 0) / n, mv = points.reduce((s, p) => s + p.v, 0) / n;
  let num = 0, den = 0;
  for (const p of points) { num += (p.t - mt) * (p.v - mv); den += (p.t - mt) ** 2; }
  return den > 0 ? num / den : null;
}
const median = (v) => (v.length ? [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] : 0);

export class ObjectTracker {
  constructor(minimumConfidence = 0.45) {
    this.minimumConfidence = minimumConfidence;
    this.maxMissing = 1.0; this.minimumOverlap = 0.2; this.velocityWindow = 1.0;
    this.movingBearingRate = 4.0; this.movingClosingSpeed = 0.4; this.movingSamples = 5;
    this.reset();
  }
  reset() { this.tracks = []; this.nextID = 0; }
  get current() { return this.tracks.map((t) => t.object); }

  update(objects, now) {
    const dets = objects.filter((o) => o.confidence >= this.minimumConfidence);
    const pairs = [];
    this.tracks.forEach((track, ti) => {
      const p = this.predicted(track, now);
      dets.forEach((d, di) => {
        if (d.label !== track.object.label) return;
        const o = iou(p, d.box);
        const reach = Math.max(p.width, p.height);
        const centre = Math.hypot(midX(p) - midX(d.box), midY(p) - midY(d.box));
        if (o >= this.minimumOverlap) pairs.push({ score: 1 + o, ti, di });
        else if (centre <= reach) pairs.push({ score: 1 - centre / Math.max(reach, 1e-6), ti, di });
      });
    });
    pairs.sort((a, b) => b.score - a.score);
    const usedT = new Set(), usedD = new Set();
    for (const p of pairs) {
      if (usedT.has(p.ti) || usedD.has(p.di)) continue;
      usedT.add(p.ti); usedD.add(p.di);
      this.absorb(dets[p.di], this.tracks[p.ti], now);
    }
    dets.forEach((d, di) => {
      if (usedD.has(di)) return;
      this.nextID += 1;
      this.tracks.push({
        object: { id: this.nextID, label: d.label, box: d.box, distance: d.distance, bearing: d.bearing, confidence: d.confidence,
          age: 1, firstSeen: now, lastSeen: now, bearingRate: null, closingSpeed: null, isMoving: false },
        history: [{ t: now, x: midX(d.box), y: midY(d.box), bearing: d.bearing, distance: d.distance }],
      });
    });
    this.tracks = this.tracks.filter((t) => now - t.object.lastSeen <= this.maxMissing);
    this.classify();
    return this.current;
  }

  absorb(d, track, now) {
    const o = track.object;
    Object.assign(o, { box: d.box, distance: d.distance, bearing: d.bearing, confidence: d.confidence, lastSeen: now });
    o.age += 1;
    track.history.push({ t: now, x: midX(d.box), y: midY(d.box), bearing: d.bearing, distance: d.distance });
    track.history = track.history.filter((s) => now - s.t <= this.velocityWindow);
    o.bearingRate = slope(track.history.map((s) => ({ t: s.t, v: s.bearing })));
    const cs = slope(track.history.filter((s) => s.distance != null).map((s) => ({ t: s.t, v: s.distance })));
    o.closingSpeed = cs == null ? null : -cs;
  }

  predicted(track, now) {
    const box = { ...track.object.box };
    const dt = now - track.object.lastSeen;
    const vx = slope(track.history.map((s) => ({ t: s.t, v: s.x })));
    const vy = slope(track.history.map((s) => ({ t: s.t, v: s.y })));
    if (dt <= 0 || vx == null || vy == null) return box;
    box.x += vx * dt; box.y += vy * dt;
    return box;
  }

  classify() {
    const objs = this.current;
    const fixed = objs.filter((o) => !MOVERS.has(o.label));
    const ownClosing = fixed.length >= 2 ? median(fixed.map((o) => o.closingSpeed).filter((v) => v != null)) : 0;
    const ownBearing = objs.length >= 3 ? median(objs.map((o) => o.bearingRate).filter((v) => v != null)) : 0;
    for (const t of this.tracks) {
      const o = t.object;
      if (t.history.length < this.movingSamples) { o.isMoving = false; continue; }
      o.isMoving = Math.abs((o.bearingRate ?? 0) - ownBearing) >= this.movingBearingRate
        || Math.abs((o.closingSpeed ?? 0) - ownClosing) >= this.movingClosingSpeed;
    }
  }
}

const confirmed = (t) => t.age >= 2;

/** "What's ahead?" without a depth sensor. */
export function pathSummary(tracks, unit) {
  const ahead = tracks.filter((t) => confirmed(t) && Math.abs(t.bearing) <= 20);
  const movers = ahead.filter((t) => t.isMoving && (t.closingSpeed ?? 0) > 0.6).sort((a, b) => (a.distance ?? Infinity) - (b.distance ?? Infinity));
  if (movers.length) {
    const m = movers[0];
    const from = Math.abs(m.bearing) <= 5 ? '' : ` from your ${m.bearing < 0 ? 'left' : 'right'}`;
    const d = m.distance != null ? `, ${UNITS.spoken(unit, m.distance)}` : '';
    return `${capitalizedFirst(withArticle(m.label))} is coming toward you${from}${d}.`;
  }
  const withD = ahead.filter((t) => t.distance != null).sort((a, b) => a.distance - b.distance);
  if (!withD.length) {
    if (ahead.length) return `I see ${withArticle(ahead[0].label)} ahead but can't tell how far.`;
    return "I don't recognize anything ahead, and without a depth sensor I can't tell how clear it is.";
  }
  const n = withD[0];
  if (n.distance <= 1.2) return `${capitalizedFirst(withArticle(n.label))} is right in front of you, ${UNITS.spoken(unit, n.distance)}.`;
  const sideText = Math.abs(n.bearing) <= 5 ? 'straight ahead' : `slightly to your ${n.bearing < 0 ? 'left' : 'right'}`;
  return `Clear for ${UNITS.spoken(unit, n.distance)}, then ${withArticle(n.label)} ${sideText}.`;
}

export class FindGuide {
  constructor(label, unit) {
    this.label = label; this.unit = unit;
    this.repeatEvery = 3; this.lostAfter = 4; this.arriveWithin = 0.9;
    this.isFinished = false; this.bearing = null; this.beaconInterval = null;
    this.lastSpoken = null; this.lastPhraseKey = ''; this.lastSeen = null; this.startedAt = null; this.saidLost = false;
  }
  stop() { this.isFinished = true; this.bearing = null; this.beaconInterval = null; }

  /** -> { kind: 'speak'|'arrived'|'lost'|'silent', text } */
  observe(tracks, now) {
    if (this.isFinished) return { kind: 'silent' };
    if (this.startedAt == null) this.startedAt = now;
    const target = tracks.filter((t) => t.label === this.label && confirmed(t))
      .sort((a, b) => (a.distance ?? Infinity) - (b.distance ?? Infinity))[0];
    if (!target) {
      this.bearing = null; this.beaconInterval = null;
      const since = now - (this.lastSeen ?? this.startedAt ?? now);
      if (!this.saidLost && since >= this.lostAfter) {
        this.saidLost = true;
        return { kind: 'lost', text: this.lastSeen == null
          ? `I don't see ${withArticle(this.label)} yet. Turn slowly and I'll keep looking.`
          : `I lost the ${spokenName(this.label)}. Turn slowly and I'll keep looking.` };
      }
      return { kind: 'silent' };
    }
    this.lastSeen = now; this.saidLost = false; this.bearing = target.bearing;
    const aim = Math.min(1, Math.abs(target.bearing) / 45);
    const far = Math.min(1, (target.distance ?? 5) / 5);
    this.beaconInterval = 0.15 + 0.6 * aim + 0.45 * far;
    if (target.distance != null && target.distance <= this.arriveWithin && Math.abs(target.bearing) <= 20) {
      this.stop();
      return { kind: 'arrived', text: `You've reached the ${spokenName(this.label)}.` };
    }
    const key = FindGuide.directionKey(target.bearing);
    const due = this.lastSpoken == null || now - this.lastSpoken >= this.repeatEvery;
    if (key === this.lastPhraseKey && !due) return { kind: 'silent' };
    this.lastSpoken = now; this.lastPhraseKey = key;
    return { kind: 'speak', text: FindGuide.phrase(this.label, target.bearing, target.distance, this.unit) };
  }

  static directionKey(b) {
    const a = Math.abs(b), s = b < 0 ? 'l' : 'r';
    if (a <= 8) return 'ahead';
    if (a <= 22) return `slight-${s}`;
    if (a <= 45) return `side-${s}`;
    return `far-${s}`;
  }

  static phrase(label, bearing, distance, unit) {
    const name = capitalizedFirst(spokenName(label));
    const s = bearing < 0 ? 'left' : 'right';
    const a = Math.abs(bearing);
    const where = a <= 8 ? 'straight ahead' : a <= 22 ? `slightly to your ${s}` : a <= 45 ? `to your ${s}` : `far to your ${s}. Turn ${s}`;
    const tail = distance != null ? `, ${UNITS.spoken(unit, distance)}` : '';
    return `${name} ${where}${tail}.`;
  }
}

export const TextFinder = {
  words: (s) => s.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean),
  match(lines, query) {
    const filler = new Set(['sign', 'the', 'a', 'an', 'text', 'label', 'that', 'says', 'word', 'words']);
    const wanted = TextFinder.words(query).filter((w) => !filler.has(w));
    if (!wanted.length) return null;
    const hits = lines.filter((line) => {
      const have = TextFinder.words(line.text);
      return wanted.every((w) => have.some((h) => h === w || (h.startsWith(w) && !/^\d+$/.test(w))));
    });
    return hits.sort((a, b) => b.confidence - a.confidence)[0] ?? null;
  },
  phrase(line) {
    const x = midX(line.box), y = midY(line.box);
    const s = x < 0.35 ? 'to your left' : x > 0.65 ? 'to your right' : 'ahead';
    const h = y < 0.3 ? ', up high' : y > 0.7 ? ', low down' : '';
    return `“${line.text}” is ${s}${h}.`;
  },
};

export { direction };
