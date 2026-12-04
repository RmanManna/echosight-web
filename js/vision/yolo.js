// YOLOv8n pre/post-processing, matching the iOS detector: 640x640 input, stretched to fill
// (Vision's .scaleFill), confidence 0.25, IoU 0.45.
import { COCO } from '../core/voiceCommand.js';

export const YOLO_SIZE = 640;

/** RGBA 640x640 (already stretched) -> RGB float 0..1 CHW. */
export function yoloInput(resized) {
  const S = YOLO_SIZE, plane = S * S, t = new Float32Array(3 * plane), d = resized.data;
  for (let p = 0; p < plane; p++) {
    t[p] = d[p * 4] / 255; t[plane + p] = d[p * 4 + 1] / 255; t[2 * plane + p] = d[p * 4 + 2] / 255;
  }
  return t;
}

/** Output [1, 84, 8400] -> detections with normalized top-left boxes. */
export function yoloDecode(data, conf = 0.25, iouThr = 0.45, maxDet = 100) {
  const N = 8400, C = 80, S = YOLO_SIZE;
  const cands = [];
  for (let i = 0; i < N; i++) {
    let best = 0, cls = -1;
    for (let c = 0; c < C; c++) {
      const v = data[(4 + c) * N + i];
      if (v > best) { best = v; cls = c; }
    }
    if (best < conf) continue;
    const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
    cands.push({ cls, score: best, x: (cx - w / 2) / S, y: (cy - h / 2) / S, w: w / S, h: h / S });
  }
  cands.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const c of cands) {
    let ok = true;
    for (const k of keep) {
      if (k.cls !== c.cls) continue;
      const x0 = Math.max(c.x, k.x), y0 = Math.max(c.y, k.y);
      const x1 = Math.min(c.x + c.w, k.x + k.w), y1 = Math.min(c.y + c.h, k.y + k.h);
      const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
      if (inter / (c.w * c.h + k.w * k.h - inter) > iouThr) { ok = false; break; }
    }
    if (ok) keep.push(c);
    if (keep.length >= maxDet) break;
  }
  return keep.map((k) => {
    const x = Math.max(0, k.x), y = Math.max(0, k.y);
    return { label: COCO[k.cls], confidence: k.score,
      box: { x, y, width: Math.min(1, k.x + k.w) - x, height: Math.min(1, k.y + k.h) - y } };
  });
}
