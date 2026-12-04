// Port of GlassesCore/Geometry.swift, DepthScene.Zone and HapticPattern.swift.

export const rect = (x, y, width, height) => ({ x, y, width, height });
export const midX = (r) => r.x + r.width / 2;
export const midY = (r) => r.y + r.height / 2;
export const maxX = (r) => r.x + r.width;
export const maxY = (r) => r.y + r.height;
export const area = (r) => Math.max(0, r.width) * Math.max(0, r.height);

export function intersection(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(maxX(a), maxX(b)), y1 = Math.min(maxY(a), maxY(b));
  if (!(x1 > x0 && y1 > y0)) return null;
  return rect(x0, y0, x1 - x0, y1 - y0);
}

export function iou(a, b) {
  const inter = intersection(a, b);
  if (!inter) return 0;
  const u = area(a) + area(b) - area(inter);
  return u > 0 ? area(inter) / u : 0;
}

/** Bearing in degrees (negative = left) -> farLeft | left | ahead | right | farRight. */
export function direction(bearing) {
  if (bearing < -22) return 'farLeft';
  if (bearing < -8) return 'left';
  if (bearing <= 8) return 'ahead';
  if (bearing <= 22) return 'right';
  return 'farRight';
}

export const DIRECTION_SPOKEN = {
  farLeft: 'on your far left', left: 'to your left', ahead: 'ahead', right: 'to your right', farRight: 'on your far right',
};

/** left | right | both */
export function side(dir) {
  if (dir === 'farLeft' || dir === 'left') return 'left';
  if (dir === 'ahead') return 'both';
  return 'right';
}

/** The three walking lanes: left | ahead | right. */
export function zoneOf(dir) {
  const s = side(dir);
  return s === 'both' ? 'ahead' : s;
}
export const ZONES = ['left', 'ahead', 'right'];

export const UNITS = {
  short(unit, m) {
    return unit === 'feet' ? `${Math.round(m * 3.28084)} ft` : `${m.toFixed(1)} m`;
  },
  spoken(unit, m) {
    if (unit === 'feet') {
      const v = Math.max(1, Math.round(m * 3.28084));
      return `${v} ${v === 1 ? 'foot' : 'feet'}`;
    }
    if (m < 3) {
      const value = Math.max(0.5, Math.round(m * 2) / 2);
      const text = value === Math.round(value) ? String(value) : value.toFixed(1);
      return `${text} ${value === 1 ? 'meter' : 'meters'}`;
    }
    return `${Math.round(m)} meters`;
  },
};

export const capitalizedFirst = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

// ---- Haptic patterns (same vibration language as the glasses) ----

export function pulses(count, sideName, intensity, onMs, offMs) {
  const level = Math.round(Math.min(1, Math.max(0, intensity)) * 255);
  const l = sideName === 'right' ? 0 : level;
  const r = sideName === 'left' ? 0 : level;
  const steps = [];
  const n = Math.max(1, count);
  for (let i = 0; i < n; i++) {
    steps.push({ left: l, right: r, ms: onMs });
    if (i < count - 1) steps.push({ left: 0, right: 0, ms: offMs });
  }
  return steps;
}

export const Haptic = {
  forAlert(level, dir, distance, warnDistance) {
    const closeness = distance != null && warnDistance > 0 ? 1 - Math.min(1, Math.max(0, distance / warnDistance)) : 0.5;
    if (level === 'urgent') return pulses(4, side(dir), 1.0, 90, 60);
    if (level === 'warning') return pulses(2, side(dir), 0.5 + 0.4 * closeness, 140, 120);
    return pulses(1, side(dir), 0.35, 80, 0);
  },
  obstacle(dir) {
    const s = side(dir);
    return [{ left: s === 'right' ? 0 : 230, right: s === 'left' ? 0 : 230, ms: 450 }];
  },
  wall: [{ left: 255, right: 255, ms: 700 }],
  overhead(dir) { return pulses(3, side(dir), 1.0, 220, 110); },
  forHazard(h) {
    if (h.kind === 'wall') return Haptic.wall;
    if (h.kind === 'overhead') return Haptic.overhead(direction(h.bearing));
    return Haptic.obstacle(direction(h.bearing));
  },
  acknowledge: pulses(2, 'both', 0.3, 40, 60),
  beacon(bearing) {
    return pulses(1, bearing < -8 ? 'left' : bearing > 8 ? 'right' : 'both', 0.45, 45, 0);
  },
};
