// Ports of FaceAlignment.swift, FaceEmbedding.swift, FamiliarMatching.swift and EnrollmentCoach.swift.

export const TEMPLATE = [
  [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041],
];

/** Least-squares similarity transform carrying `from` onto `to`: x' = a·x − b·y + tx, y' = b·x + a·y + ty. */
export function fitSimilarity(from, to) {
  if (from.length !== to.length || from.length < 2) return null;
  const n = from.length;
  let sx = 0, sy = 0, su = 0, sv = 0, s2 = 0, sxuyv = 0, sxvyu = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = from[i], [u, v] = to[i];
    sx += x; sy += y; su += u; sv += v;
    s2 += x * x + y * y;
    sxuyv += x * u + y * v;
    sxvyu += x * v - y * u;
  }
  const spread = s2 - (sx * sx + sy * sy) / n;
  if (!(spread > 1e-12)) return null;
  const mx = sx / n, my = sy / n, mu = su / n, mv = sv / n;
  const a = (sxuyv - n * (mx * mu + my * mv)) / spread;
  const b = (sxvyu - n * (mx * mv - my * mu)) / spread;
  return { a, b, tx: mu - (a * mx - b * my), ty: mv - (b * mx + a * my) };
}

export const applyT = (t, [x, y]) => [t.a * x - t.b * y + t.tx, t.b * x + t.a * y + t.ty];

/** Five points ordered viewer's-left first: eyes, nose, mouth corners (as FaceAlignment.Landmarks). */
export function orderLandmarks(eyeA, eyeB, nose, mouthA, mouthB) {
  const [e1, e2] = eyeA[0] <= eyeB[0] ? [eyeA, eyeB] : [eyeB, eyeA];
  const [m1, m2] = mouthA[0] <= mouthB[0] ? [mouthA, mouthB] : [mouthB, mouthA];
  return [e1, e2, nose, m1, m2];
}

export function alignmentTransform(points) { return fitSimilarity(points, TEMPLATE); }

export function residual(t, points) {
  let s = 0;
  points.forEach((p, i) => {
    const q = applyT(t, p);
    s += Math.hypot(q[0] - TEMPLATE[i][0], q[1] - TEMPLATE[i][1]);
  });
  return s / points.length;
}

/** Rough head turn (yaw) and tilt (pitch) in radians from five landmarks. NaN if unknown. */
export function headPose(points) {
  const [le, re, nose, lm, rm] = points;
  const eyeMid = [(le[0] + re[0]) / 2, (le[1] + re[1]) / 2];
  const mouthMid = [(lm[0] + rm[0]) / 2, (lm[1] + rm[1]) / 2];
  const eyeDist = Math.hypot(re[0] - le[0], re[1] - le[1]);
  if (eyeDist < 1e-6) return { yaw: NaN, pitch: NaN };
  // Nose offset sideways relative to the eye midpoint, in eye-distances (~0 when frontal).
  const ax = [(re[0] - le[0]) / eyeDist, (re[1] - le[1]) / eyeDist];
  const off = (nose[0] - eyeMid[0]) * ax[0] + (nose[1] - eyeMid[1]) * ax[1];
  const yaw = Math.asin(Math.max(-1, Math.min(1, (off / eyeDist) * 1.1)));
  // Where the nose sits between eyes and mouth (≈0.45 frontal).
  const down = Math.hypot(mouthMid[0] - eyeMid[0], mouthMid[1] - eyeMid[1]);
  const along = ((nose[0] - eyeMid[0]) * (mouthMid[0] - eyeMid[0]) + (nose[1] - eyeMid[1]) * (mouthMid[1] - eyeMid[1])) / (down * down || 1);
  const pitch = Math.asin(Math.max(-1, Math.min(1, (along - 0.45) * 2.2)));
  return { yaw, pitch };
}

// ---------- Embeddings ----------

export function normalize(raw) {
  if (!raw?.length) return null;
  let n = 0;
  for (const v of raw) { if (!Number.isFinite(v)) return null; n += v * v; }
  n = Math.sqrt(n);
  if (!(n > 0)) return null;
  return Float32Array.from(raw, (v) => v / n);
}

export function cosine(a, b) {
  if (a.length !== b.length) return null;
  let d = 0;
  for (let i = 0; i < a.length; i++) d += a[i] * b[i];
  return Math.max(-1, Math.min(1, d));
}

export function fused(a, b) { return normalize(a.map((v, i) => v + b[i])); }

export function bestSimilarity(e, samples) {
  let best = null;
  for (const s of samples) { const v = cosine(e, s); if (v != null && (best == null || v > best)) best = v; }
  return best;
}

// ---------- Matching ----------

export const defaultMatchPolicy = () => ({
  minimumSimilarity: 0.40, margin: 0.07, announceSimilarity: 0.46,
  requiredAgreeingFrames: 3, window: 2.5, cooldown: 120, minimumQuality: 0.35, minimumSize: 0.08,
});

/** face: { quality, size, similarities: {id: sim} } -> { kind, id?, similarity? } */
export function decide(face, policy) {
  if (face.quality < policy.minimumQuality) return { kind: 'tooBlurryOrAngled' };
  if (face.size < policy.minimumSize) return { kind: 'tooSmall' };
  const sorted = Object.entries(face.similarities).sort((a, b) => b[1] - a[1]);
  if (!sorted.length) return { kind: 'noOneEnrolled' };
  const [id, best] = sorted[0];
  if (best < policy.minimumSimilarity) return { kind: 'unknown', similarity: best };
  if (sorted.length > 1 && best - sorted[1][1] < policy.margin) return { kind: 'ambiguous', similarity: best };
  return { kind: 'candidate', id, similarity: best };
}

export class FamiliarMatcher {
  constructor(policy = defaultMatchPolicy(), names = {}) {
    this.policy = policy; this.names = names;
    this.evidence = {}; this.lastAnnounced = {};
  }
  reset() { this.evidence = {}; }

  /** Returns { id, name, spoken } when an announcement is due. */
  observe(faces, now) {
    const p = this.policy;
    const candidates = faces.map((f) => decide(f, p)).filter((d) => d.kind === 'candidate');
    const ids = candidates.map((c) => c.id);
    if (new Set(ids).size < ids.length) { this.evidence = {}; return null; }
    if (faces.length === 1 && ids.length === 1) {
      const only = ids[0];
      for (const k of Object.keys(this.evidence)) if (k !== only) delete this.evidence[k];
    }
    for (const c of candidates) (this.evidence[c.id] ??= []).push({ time: now, similarity: c.similarity });
    for (const k of Object.keys(this.evidence)) this.evidence[k] = this.evidence[k].filter((e) => now - e.time <= p.window);
    for (const id of ids) {
      const frames = this.evidence[id] ?? [];
      if (frames.length < p.requiredAgreeingFrames) continue;
      const mean = frames.reduce((s, f) => s + f.similarity, 0) / frames.length;
      if (mean < p.announceSimilarity || !this.names[id]) continue;
      if (this.lastAnnounced[id] != null && now - this.lastAnnounced[id] < p.cooldown) continue;
      this.lastAnnounced[id] = now;
      this.evidence[id] = [];
      return { id, name: this.names[id], spoken: `Someone saved as ${this.names[id]} may be nearby.` };
    }
    return null;
  }
}

// ---------- Enrollment ----------

const POSE_INSTRUCTION = {
  straight: 'look straight at the camera', left: 'turn your head a little to your left',
  right: 'turn your head a little to your right', up: 'lift your chin a little', down: 'lower your chin a little',
};
const sentence = (s) => s[0].toUpperCase() + s.slice(1) + '.';

export function enrollmentSteps(wearsGlasses) {
  const round = ['straight', 'left', 'right', 'up', 'down'];
  if (wearsGlasses) {
    const on = round.map((pose, i) => ({ pose, prompt: i === 0 ? sentence(`with your glasses on, ${POSE_INSTRUCTION[pose]}`) : sentence(POSE_INSTRUCTION[pose]) }));
    const off = round.map((pose, i) => ({ pose, prompt: i === 0 ? sentence(`now take your glasses off, and ${POSE_INSTRUCTION[pose]}`) : sentence(POSE_INSTRUCTION[pose]) }));
    return [...on, ...off];
  }
  return [
    ...round.map((pose) => ({ pose, prompt: sentence(POSE_INSTRUCTION[pose]) })),
    ...['straight', 'left', 'right'].map((pose) => ({ pose, prompt: sentence(`${POSE_INSTRUCTION[pose]} again`) })),
  ];
}

export const enrollmentPolicy = { minimumBrightness: 0.15, minimumSize: 0.18, minimumQuality: 0.5, maximumResidual: 8.0,
  straightWithin: 0.15, turnedBeyond: 0.12, tooFarBeyond: 0.6 };

/** c: { faces, quality, size, brightness, yaw, pitch, alignmentResidual } -> null (accept) or problem sentence. */
export function judgeCapture(c, step, name, p = enrollmentPolicy) {
  if (c.faces === 0) return "I can't see a face.";
  if (c.faces > 1) return `Only ${name} should be in view.`;
  if (c.brightness < p.minimumBrightness) return "It's too dark. Find more light.";
  if (c.size < p.minimumSize) return 'Move a little closer.';
  if (c.quality < p.minimumQuality) return 'Hold still. The picture is blurry.';
  if (c.alignmentResidual == null || c.alignmentResidual > p.maximumResidual) return 'Face the camera more directly.';
  if (step.pose === 'straight') {
    if (Number.isNaN(c.yaw) || Number.isNaN(c.pitch)) return null;
    if (Math.abs(c.yaw) > p.straightWithin || Math.abs(c.pitch) > p.straightWithin) return sentence(POSE_INSTRUCTION.straight);
    return null;
  }
  const angle = step.pose === 'left' || step.pose === 'right' ? c.yaw : c.pitch;
  if (Number.isNaN(angle)) return null;
  if (Math.abs(angle) > p.tooFarBeyond) return "That's too far. Turn back a little.";
  if (Math.abs(angle) < p.turnedBeyond) return sentence(POSE_INSTRUCTION[step.pose]);
  return null;
}
