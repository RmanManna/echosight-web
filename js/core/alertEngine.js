// Port of GlassesCore/AlertEngine.swift. Same rules, thresholds and wording.
// The web version has no depth sensor (no LiDAR / IR lattice in the browser), so depth-only
// hazards (walls, head height) are not produced; distances come from object size, exactly as
// the iOS app does on iPhones without LiDAR.
import { direction, zoneOf, ZONES, Haptic, capitalizedFirst } from './geometry.js';
import { Phrasebook, spokenName, withArticle } from './phrasebook.js';

export const PACE = {
  calm: { gap: 5, quietGap: 14 },
  standard: { gap: 3, quietGap: 8 },
  frequent: { gap: 1.8, quietGap: 4 },
};

export const defaultAlertSettings = () => ({
  warnDistance: 2.5,
  urgentDistance: 1.0,
  repeatInterval: 20,
  minimumConfidence: 0.45,
  verbosity: 'normal', // minimal | normal | detailed
  unit: 'meters',
  pace: 'standard',
  language: 'english',
});

const LEVEL = { info: 0, warning: 1, urgent: 2 };

export const FAR_HAZARDS = new Set(['car', 'bus', 'truck', 'motorcycle', 'bicycle', 'train', 'traffic light', 'stop sign']);
export const MOVERS = new Set(['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'dog', 'horse', 'train']);
export const CROSSING_SIGNALS = new Set(['traffic light', 'stop sign', 'crosswalk']);
const LARGE = new Set(['person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck', 'boat', 'bench', 'horse', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'couch', 'bed', 'dining table', 'refrigerator', 'chair',
  'potted plant', 'toilet', 'oven', 'door', 'pole', 'stairs', 'crosswalk', 'barrier', 'trash can']);
const MEDIUM = new Set(['dog', 'cat', 'sheep', 'suitcase', 'backpack', 'tv', 'sink', 'fire hydrant', 'parking meter',
  'stop sign', 'traffic light', 'skateboard', 'umbrella', 'microwave', 'traffic cone', 'bollard', 'curb', 'fire extinguisher']);

export function sizeTier(label, boxArea = 0) {
  if (LARGE.has(label)) return 3;
  if (MEDIUM.has(label) || boxArea > 0.15) return 2;
  return 1;
}

const INF = Infinity;
const dist = (o) => (o.distance ?? INF);

export class AlertEngine {
  constructor(settings = defaultAlertSettings()) {
    this.settings = settings;
    this.reset();
  }
  get words() { return new Phrasebook(this.settings.language, this.settings.unit); }

  reset() {
    this.tracks = [];
    this.nextID = 0;
    this.lastAnnouncement = -INF;
    this.lastUrgent = -INF;
  }

  /** Returns at most one alert: { level, message, haptic, key, bearing }. */
  evaluate(objects, now, canSpeak = true) {
    this.updateTracks(objects, now);
    const chosen = this.choose(this.objectCandidates(now), now, canSpeak);
    if (!chosen) return null;
    this.record(chosen, now);
    return { level: chosen.level, message: chosen.message, haptic: chosen.haptic, key: chosen.key, bearing: chosen.bearing };
  }

  updateTracks(objects, now) {
    const s = this.settings;
    const matched = new Set();
    const sorted = [...objects].sort((a, b) => b.confidence - a.confidence);
    for (const o of sorted) {
      if (o.confidence < s.minimumConfidence) continue;
      let best = null;
      for (const t of this.tracks) {
        if (t.label !== o.label || matched.has(t.id) || Math.abs(t.bearing - o.bearing) >= 14) continue;
        if (t.distance != null && o.distance != null && !(Math.abs(t.distance - o.distance) < Math.max(0.8, 0.35 * o.distance))) continue;
        if (!best || Math.abs(t.bearing - o.bearing) < Math.abs(best.bearing - o.bearing)) best = t;
      }
      if (best) {
        best.bearing = best.bearing * 0.4 + o.bearing * 0.6;
        best.distance = o.distance;
        if (o.distance != null) {
          best.history.push({ t: now, d: o.distance });
          best.history = best.history.filter((h) => now - h.t <= 1.5);
        }
        best.area = o.box.width * o.box.height;
        best.hits += 1;
        best.lastSeen = now;
        matched.add(best.id);
      } else {
        this.nextID += 1;
        this.tracks.push({
          id: this.nextID, label: o.label, bearing: o.bearing, distance: o.distance, area: o.box.width * o.box.height,
          hits: 1, lastSeen: now, announcedAt: null, announcedDistance: null, announcedLevel: null, lastUrgentAt: null,
          announcedApproaching: false, history: o.distance != null ? [{ t: now, d: o.distance }] : [],
        });
        matched.add(this.nextID);
      }
    }
    for (const t of this.tracks) if (!matched.has(t.id)) t.hits = Math.max(0, t.hits - 1);
    this.tracks = this.tracks.filter((t) => now - t.lastSeen <= (t.announcedAt == null ? 3 : 30));
  }

  static closingSpeed(t) {
    const h = t.history;
    if (h.length < 3) return null;
    const first = h[0], last = h[h.length - 1];
    if (last.t - first.t < 0.6) return null;
    return (first.d - last.d) / (last.t - first.t);
  }

  objectCandidates(now) {
    const s = this.settings, w = this.words;
    const visible = this.tracks.filter((t) => t.lastSeen === now && t.hits >= 2);
    const staticSpeeds = visible.filter((t) => !MOVERS.has(t.label)).map(AlertEngine.closingSpeed).filter((v) => v != null).sort((a, b) => a - b);
    const ownSpeed = staticSpeeds.length ? staticSpeeds[Math.floor(staticSpeeds.length / 2)] : 0;
    const groups = new Map();
    for (const t of visible) {
      const key = `${t.label}|${zoneOf(direction(t.bearing))}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(t);
    }
    const out = [];
    for (const [key, members] of groups) {
      const nearest = members.reduce((a, b) => (dist(b) < dist(a) ? b : a));
      const tier = Math.max(...members.map((m) => sizeTier(m.label, m.area)));
      const approaching = MOVERS.has(nearest.label) && Math.abs(nearest.bearing) <= 35
        && dist(nearest) <= 5 && ((AlertEngine.closingSpeed(nearest) ?? 0) - ownSpeed) > 0.6;
      const level = this.level(nearest.label, tier, nearest.distance, nearest.bearing, approaching);
      if (level == null || nearest.hits < (level === 'urgent' ? 2 : 3)) continue;

      const dir = direction(nearest.bearing);
      const isSignal = CROSSING_SIGNALS.has(nearest.label);
      let text;
      if (approaching && nearest.distance != null) {
        text = w.approaching(nearest.label, zoneOf(dir) === 'ahead' ? null : dir, nearest.distance);
      } else {
        text = this.phrase(nearest.label, members.length, dir, nearest.distance, level === 'info' && !isSignal);
      }
      if (level === 'urgent') text = w.stopPrefix + text;
      else if (level === 'info' && !isSignal) text = w.alsoPrefix + text;

      const prevLevels = members.map((m) => m.announcedLevel).filter((v) => v != null);
      const previous = prevLevels.length ? prevLevels.reduce((a, b) => (LEVEL[b] > LEVEL[a] ? b : a)) : null;
      const urgentTimes = members.map((m) => m.lastUrgentAt).filter((v) => v != null);
      out.push({
        key, trackIDs: members.map((m) => m.id), level, tier, distance: nearest.distance, bearing: nearest.bearing, message: text,
        haptic: level === 'info' ? null : Haptic.forAlert(level, dir, nearest.distance, s.warnDistance),
        isNew: members.some((m) => m.announcedAt == null) || (approaching && !nearest.announcedApproaching),
        needsRepeat: this.needsRepeat(nearest, level, previous, now),
        lastUrgentAt: urgentTimes.length ? Math.max(...urgentTimes) : null,
        isSignal, approaching,
        inPath: Math.abs(nearest.bearing) <= 18,
      });
    }
    return out;
  }

  level(label, tier, distance, bearing, approaching) {
    const s = this.settings;
    const rightInFront = Math.abs(bearing) <= 15;
    const warn = s.warnDistance;
    const isSignal = CROSSING_SIGNALS.has(label);
    let level = null;
    if (distance != null) {
      const d = distance;
      if (tier >= 2 && d <= s.urgentDistance && (Math.abs(bearing) <= 22 || d <= s.urgentDistance * 0.6)) level = 'urgent';
      else if (approaching) level = d <= 1.8 ? 'urgent' : 'warning';
      else if (tier >= 2 && rightInFront && d <= warn) level = 'warning';
      else if (isSignal && Math.abs(bearing) <= 40 && d <= 20) level = 'info';
      else if (s.verbosity === 'detailed' && d <= warn * 3) level = tier >= 2 && d <= warn ? 'warning' : 'info';
    } else if (isSignal || (s.verbosity === 'detailed' && tier >= 2)) {
      level = 'info';
    }
    if (s.verbosity === 'minimal' && level !== 'urgent') return null;
    return level;
  }

  needsRepeat(t, level, previousLevel, now) {
    if (t.announcedAt == null) return false;
    if (previousLevel != null && LEVEL[level] > LEVEL[previousLevel]) return true;
    if (t.distance != null && t.announcedDistance != null && t.announcedDistance - t.distance > 0.7 && t.distance < t.announcedDistance * 0.65) return true;
    const straightAhead = direction(t.bearing) === 'ahead';
    const close = dist(t) <= this.settings.warnDistance * 0.7;
    return LEVEL[level] >= LEVEL.warning && straightAhead && close && now - t.announcedAt >= Math.max(10, this.settings.repeatInterval);
  }

  choose(candidates, now, canSpeak) {
    const pace = PACE[this.settings.pace] ?? PACE.standard;
    const priority = (a, b) => {
      if (a.tier !== b.tier) return b.tier - a.tier;
      if (a.inPath !== b.inPath) return a.inPath ? -1 : 1;
      return dist(a) - dist(b);
    };
    const urgent = candidates
      .filter((c) => c.level === 'urgent' && (c.lastUrgentAt == null || now - c.lastUrgentAt >= 6))
      .sort((a, b) => dist(a) - dist(b));
    if (urgent.length && now - this.lastUrgent >= 1.5) return urgent[0];

    if (!canSpeak || now - this.lastAnnouncement < pace.gap) return null;

    const warnings = candidates.filter((c) => c.level === 'warning' && (c.isNew || c.needsRepeat)).sort(priority);
    if (warnings.length) return warnings[0];

    const signal = candidates.filter((c) => c.isSignal && c.isNew).sort(priority)[0];
    if (signal) return signal;

    if (now - this.lastAnnouncement < pace.quietGap) return null;
    return candidates.filter((c) => c.level === 'info' && c.isNew).sort(priority)[0] ?? null;
  }

  record(c, now) {
    this.lastAnnouncement = now;
    if (c.level === 'urgent') this.lastUrgent = now;
    for (const t of this.tracks) {
      if (!c.trackIDs.includes(t.id)) continue;
      t.announcedAt = now;
      t.announcedDistance = t.distance;
      t.announcedLevel = t.announcedLevel == null || LEVEL[c.level] > LEVEL[t.announcedLevel] ? c.level : t.announcedLevel;
      if (c.level === 'urgent') t.lastUrgentAt = now;
      if (c.approaching) t.announcedApproaching = true;
    }
  }

  phrase(label, count, dir, distance, withArt) {
    const w = this.words;
    const name = count > 1 ? w.counted(count, label) : withArt ? w.withArticle(label) : capitalizedFirst(w.name(label));
    let text = `${name} ${w.direction(dir)}`;
    if (distance != null) text += count > 1 ? w.nearest(distance, label) : `, ${w.distance(distance)}`;
    return text;
  }

  // ---- On-demand descriptions ----

  describeScene(objects) {
    const w = this.words, s = this.settings;
    const visible = objects.filter((o) => o.confidence >= s.minimumConfidence);
    if (!visible.length) return w.nothingAtAll;
    const groups = new Map();
    for (const o of visible) {
      if (!groups.has(o.label)) groups.set(o.label, []);
      groups.get(o.label).push(o);
    }
    const sorted = [...groups.values()]
      .map((g) => g.reduce((a, b) => (dist(b) < dist(a) ? b : a)))
      .sort((a, b) => {
        const ta = sizeTier(a.label, a.box.width * a.box.height), tb = sizeTier(b.label, b.box.width * b.box.height);
        return ta !== tb ? tb - ta : dist(a) - dist(b);
      });
    const parts = sorted.slice(0, 5).map((o) => {
      const count = groups.get(o.label).length;
      const name = count > 1 ? w.counted(count, o.label) : s.language === 'english' ? `a ${spokenName(o.label)}` : w.withArticle(o.label);
      let text = `${name} ${w.direction(direction(o.bearing))}`;
      if (o.distance != null) text += count > 1 ? w.nearest(o.distance, o.label) : `, ${w.distance(o.distance)}`;
      return text;
    });
    let sentence = w.iSee(parts);
    if (sorted.length > 5) sentence += w.andMoreKinds(sorted.length - 5);
    return sentence;
  }

  describeAhead(objects) {
    const w = this.words;
    const ahead = objects
      .filter((o) => o.confidence >= this.settings.minimumConfidence && Math.abs(o.bearing) <= 15)
      .sort((a, b) => dist(a) - dist(b));
    if (ahead.length) {
      const first = ahead[0];
      let text = `${capitalizedFirst(w.withArticle(first.label))} ${w.aheadWord}`;
      if (first.distance != null) text += `, ${w.distance(first.distance)}`;
      return text + '.';
    }
    return w.wayClear;
  }

  zoneStatuses(objects) {
    const s = this.settings;
    return ZONES.map((zone) => {
      let best = null;
      for (const o of objects) {
        if (o.confidence < s.minimumConfidence || zoneOf(direction(o.bearing)) !== zone) continue;
        if (sizeTier(o.label, o.box.width * o.box.height) < 2 || o.distance == null) continue;
        if (!best || o.distance < best.distance) best = { distance: o.distance, label: spokenName(o.label) };
      }
      if (!best || best.distance > s.warnDistance * 2) return { zone, distance: null, label: null, level: null };
      const level = best.distance <= s.urgentDistance ? 'urgent' : best.distance <= s.warnDistance ? 'warning' : null;
      return { zone, ...best, level };
    });
  }

  find(label, objects) {
    const w = this.words;
    const matches = objects
      .filter((o) => o.label === label && o.confidence >= this.settings.minimumConfidence * 0.8)
      .sort((a, b) => dist(a) - dist(b));
    if (!matches.length) return w.notFound(label);
    const n = matches[0];
    let text = `${capitalizedFirst(w.withArticle(label))} ${w.direction(direction(n.bearing))}`;
    if (n.distance != null) text += `, ${w.distance(n.distance)}`;
    return text + '.';
  }
}

export { withArticle, spokenName };
