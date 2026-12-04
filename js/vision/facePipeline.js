// Face detection (YuNet) + alignment + SFace embedding pre/post-processing.
// Pure JS so the same code runs in the browser worker and in the Node reference test.
// Mirrors OpenCV's FaceDetectorYN (2023mar model) and FaceRecognizerSF::alignCrop/feature.
import { orderLandmarks, alignmentTransform, residual, headPose, normalize, fused } from '../core/face.js';

export const YUNET_SIZE = 640;

/** Bilinear sample of an RGBA image at (x, y); returns [r,g,b] or zeros outside (BORDER_CONSTANT). */
function sample(img, x, y, out) {
  const { data, width, height } = img;
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0;
  out[0] = out[1] = out[2] = 0;
  for (let j = 0; j < 2; j++) {
    const yy = y0 + j;
    const wy = j ? fy : 1 - fy;
    if (yy < 0 || yy >= height || wy === 0) continue;
    for (let i = 0; i < 2; i++) {
      const xx = x0 + i;
      const wx = i ? fx : 1 - fx;
      if (xx < 0 || xx >= width || wx === 0) continue;
      const k = (yy * width + xx) * 4, w = wx * wy;
      out[0] += data[k] * w; out[1] += data[k + 1] * w; out[2] += data[k + 2] * w;
    }
  }
  return out;
}

/**
 * Letterbox an RGBA image (top-left aligned, zero padding) to 640x640 BGR float CHW, as
 * FaceDetectorYN expects. Returns { tensor, scale } where original = model / scale.
 * `resized` may be supplied (an already-resized RGBA 640x640 image) to skip the JS resize.
 */
export function yunetInput(img, resized = null) {
  const S = YUNET_SIZE;
  const scale = Math.min(S / img.width, S / img.height);
  const t = new Float32Array(3 * S * S);
  const plane = S * S;
  if (resized) {
    const d = resized.data;
    for (let p = 0; p < plane; p++) {
      t[p] = d[p * 4 + 2]; t[plane + p] = d[p * 4 + 1]; t[2 * plane + p] = d[p * 4];
    }
    return { tensor: t, scale };
  }
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  const px = [0, 0, 0];
  const sx = img.width / w, sy = img.height / h;
  for (let y = 0; y < h; y++) {
    const srcY = (y + 0.5) * sy - 0.5;
    for (let x = 0; x < w; x++) {
      sample(img, (x + 0.5) * sx - 0.5, srcY, px);
      const p = y * S + x;
      t[p] = px[2]; t[plane + p] = px[1]; t[2 * plane + p] = px[0];
    }
  }
  return { tensor: t, scale };
}

function nms(faces, thr) {
  faces.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of faces) {
    let ok = true;
    for (const k of keep) {
      const x0 = Math.max(f.x, k.x), y0 = Math.max(f.y, k.y);
      const x1 = Math.min(f.x + f.w, k.x + k.w), y1 = Math.min(f.y + f.h, k.y + k.h);
      const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
      if (inter / (f.w * f.h + k.w * k.h - inter) > thr) { ok = false; break; }
    }
    if (ok) keep.push(f);
  }
  return keep;
}

/** Decode the 12 YuNet outputs into faces in ORIGINAL image pixels. */
export function yunetDecode(out, scale, scoreThreshold = 0.7, nmsThreshold = 0.3) {
  const S = YUNET_SIZE;
  const faces = [];
  for (const stride of [8, 16, 32]) {
    const cols = S / stride, rows = S / stride;
    const cls = out[`cls_${stride}`].data, obj = out[`obj_${stride}`].data;
    const bbox = out[`bbox_${stride}`].data, kps = out[`kps_${stride}`].data;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[idx])) * Math.min(1, Math.max(0, obj[idx])));
        if (score < scoreThreshold) continue;
        const cx = (c + bbox[idx * 4]) * stride, cy = (r + bbox[idx * 4 + 1]) * stride;
        const w = Math.exp(bbox[idx * 4 + 2]) * stride, h = Math.exp(bbox[idx * 4 + 3]) * stride;
        const pts = [];
        for (let n = 0; n < 5; n++) pts.push([((kps[idx * 10 + 2 * n] + c) * stride) / scale, ((kps[idx * 10 + 2 * n + 1] + r) * stride) / scale]);
        faces.push({ x: (cx - w / 2) / scale, y: (cy - h / 2) / scale, w: w / scale, h: h / scale, score, raw: pts });
      }
    }
  }
  return nms(faces, nmsThreshold).map((f) => {
    // YuNet order: right eye, left eye, nose, right mouth corner, left mouth corner (subject's sides).
    const [e1, e2, nose, m1, m2] = f.raw;
    return { ...f, landmarks: orderLandmarks(e1, e2, nose, m1, m2) };
  });
}

/** Warp to the 112x112 aligned crop (cv2.warpAffine, INTER_LINEAR, zero border). Returns RGBA-like {data,width,height}. */
export function alignCrop(img, landmarks) {
  const t = alignmentTransform(landmarks);
  if (!t) return null;
  const S = 112, det = t.a * t.a + t.b * t.b;
  const data = new Uint8ClampedArray(S * S * 4);
  const px = [0, 0, 0];
  for (let v = 0; v < S; v++) {
    for (let u = 0; u < S; u++) {
      const du = u - t.tx, dv = v - t.ty;
      const x = (t.a * du + t.b * dv) / det, y = (-t.b * du + t.a * dv) / det;
      sample(img, x, y, px);
      const k = (v * S + u) * 4;
      data[k] = Math.round(px[0]); data[k + 1] = Math.round(px[1]); data[k + 2] = Math.round(px[2]); data[k + 3] = 255;
    }
  }
  return { crop: { data, width: S, height: S }, transform: t, residual: residual(t, landmarks) };
}

/** SFace input: RGB float 0-255 CHW, optionally mirrored. */
export function sfaceInput(crop, mirror = false) {
  const S = 112, plane = S * S, t = new Float32Array(3 * plane);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const sx = mirror ? S - 1 - x : x;
      const k = (y * S + sx) * 4, p = y * S + x;
      t[p] = crop.data[k]; t[plane + p] = crop.data[k + 1]; t[2 * plane + p] = crop.data[k + 2];
    }
  }
  return t;
}

/** Sharpness of the aligned crop: variance of the Laplacian of the gray image. */
export function sharpness(crop) {
  const S = 112, g = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) g[i] = 0.299 * crop.data[i * 4] + 0.587 * crop.data[i * 4 + 1] + 0.114 * crop.data[i * 4 + 2];
  let sum = 0, sum2 = 0, n = 0;
  for (let y = 1; y < S - 1; y++) {
    for (let x = 1; x < S - 1; x++) {
      const i = y * S + x;
      const l = g[i - 1] + g[i + 1] + g[i - S] + g[i + S] - 4 * g[i];
      sum += l; sum2 += l * l; n++;
    }
  }
  const mean = sum / n;
  return sum2 / n - mean * mean;
}

/**
 * Capture quality 0...1, standing in for Apple Vision's face-capture quality:
 * detector confidence × sharpness × how frontal the landmarks are.
 */
export function captureQuality(score, sharp, res) {
  const s = Math.min(1, Math.max(0, (score - 0.6) / 0.35));
  const k = Math.min(1, sharp / 120);
  const front = Math.min(1, Math.max(0, 1 - (res - 4) / 10));
  return Math.cbrt(s * k * front);
}

export { headPose, normalize, fused };
