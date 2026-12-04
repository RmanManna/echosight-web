// Familiar People worker: YuNet face detection + SFace embeddings (the same SFace model the
// iOS app bundles). Runs separately from obstacle detection so it can never slow it down.
// Only embeddings (128 numbers) leave this worker; no picture is stored.
import { createSession, ort } from './runtime.js';
import { yunetInput, yunetDecode, alignCrop, sfaceInput, sharpness, captureQuality, YUNET_SIZE } from '../vision/facePipeline.js';
import { normalize, fused, headPose } from '../core/face.js';

let yunet = null, sface = null, backend = '';
const MAX_SIDE = 960; // full-resolution source for alignment, capped for speed
let full = null, fctx = null;
const lb = new OffscreenCanvas(YUNET_SIZE, YUNET_SIZE);
const lctx = lb.getContext('2d', { willReadFrequently: true });

async function embed(crop) {
  const run = async (mirror) => {
    const out = await sface.run({ data: new ort.Tensor('float32', sfaceInput(crop, mirror), [1, 3, 112, 112]) });
    return normalize(Array.from(out.fc1.data));
  };
  const a = await run(false), b = await run(true);
  return a && b ? fused(a, b) : a;
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    try {
      const t0 = performance.now();
      const y = await createSession(msg.yunetURL, false); // tiny model: WASM is fastest
      const s = await createSession(msg.sfaceURL, msg.preferGPU !== false);
      yunet = y.session; sface = s.session; backend = s.backend;
      self.postMessage({ type: 'ready', backend, loadMs: performance.now() - t0 });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err?.message ?? err) });
    }
    return;
  }
  if (msg.type !== 'frame') return;
  const bitmap = msg.bitmap;
  if (!yunet) { bitmap.close(); return; }
  const t0 = performance.now();
  const k = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const W = Math.round(bitmap.width * k), H = Math.round(bitmap.height * k);
  if (!full || full.width !== W || full.height !== H) {
    full = new OffscreenCanvas(W, H);
    fctx = full.getContext('2d', { willReadFrequently: true });
  }
  fctx.drawImage(bitmap, 0, 0, W, H);
  const s = Math.min(YUNET_SIZE / W, YUNET_SIZE / H);
  lctx.clearRect(0, 0, YUNET_SIZE, YUNET_SIZE);
  lctx.fillStyle = '#000'; lctx.fillRect(0, 0, YUNET_SIZE, YUNET_SIZE);
  lctx.drawImage(bitmap, 0, 0, Math.round(W * s), Math.round(H * s));
  bitmap.close();
  const img = fctx.getImageData(0, 0, W, H);
  const { tensor, scale } = yunetInput(img, lctx.getImageData(0, 0, YUNET_SIZE, YUNET_SIZE));
  const out = await yunet.run({ input: new ort.Tensor('float32', tensor, [1, 3, YUNET_SIZE, YUNET_SIZE]) });
  const found = yunetDecode(out, scale, msg.scoreThreshold ?? 0.7, 0.3);

  let brightness = 0;
  for (let i = 0; i < img.data.length; i += 64) brightness += (0.2126 * img.data[i] + 0.7152 * img.data[i + 1] + 0.0722 * img.data[i + 2]) / 255;
  brightness /= img.data.length / 64;

  const faces = [];
  for (const f of found.slice(0, 4)) {
    const size = f.h / H;
    const al = alignCrop(img, f.landmarks);
    if (!al) continue;
    const sharp = sharpness(al.crop);
    const quality = captureQuality(f.score, sharp, al.residual);
    const pose = headPose(f.landmarks);
    // Only embed faces big enough to be worth comparing (saves time on distant faces).
    const embedding = size >= (msg.minimumSize ?? 0.08) ? await embed(al.crop) : null;
    faces.push({
      box: { x: f.x / W, y: f.y / H, width: f.w / W, height: f.h / H },
      score: f.score, size, quality, residual: al.residual, yaw: pose.yaw, pitch: pose.pitch,
      embedding: embedding ? Array.from(embedding) : null,
    });
  }
  self.postMessage({ type: 'result', id: msg.id, faces, brightness, ms: performance.now() - t0 });
};
