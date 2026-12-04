// Object detection worker: YOLOv8n (same model as the iOS app) plus cheap picture statistics
// (brightness, 3x3 spread for the covered-camera check, centre colour).
import { createSession, ort } from './runtime.js';
import { yoloInput, yoloDecode, YOLO_SIZE } from '../vision/yolo.js';

let session = null, backend = '', modelURL = '';
const canvas = new OffscreenCanvas(YOLO_SIZE, YOLO_SIZE);
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const small = new OffscreenCanvas(48, 48);
const sctx = small.getContext('2d', { willReadFrequently: true });

function stats() {
  const d = sctx.getImageData(0, 0, 48, 48).data;
  const luma = (i) => (0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]) / 255;
  const cells = new Array(9).fill(0);
  let total = 0;
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < 48; x++) {
      const l = luma((y * 48 + x) * 4);
      total += l;
      cells[Math.floor(y / 16) * 3 + Math.floor(x / 16)] += l / 256;
    }
  }
  // Centre 20% of the picture for "what colour is this?" (as FrameAnalyzer.centerColor).
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = 19; y < 29; y++) for (let x = 19; x < 29; x++) { const i = (y * 48 + x) * 4; r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; }
  return {
    brightness: total / (48 * 48),
    spread: Math.max(...cells) - Math.min(...cells),
    center: [r / n / 255, g / n / 255, b / n / 255],
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    try {
      const t0 = performance.now();
      modelURL = msg.modelURL;
      ({ session, backend } = await createSession(msg.modelURL, msg.preferGPU !== false));
      // Warm up so the first real frame isn't slow.
      await session.run({ images: new ort.Tensor('float32', new Float32Array(3 * YOLO_SIZE * YOLO_SIZE), [1, 3, YOLO_SIZE, YOLO_SIZE]) });
      self.postMessage({ type: 'ready', backend, loadMs: performance.now() - t0 });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err?.message ?? err) });
    }
    return;
  }
  if (msg.type === 'frame') {
    const bitmap = msg.bitmap;
    if (!session) { bitmap.close(); return; }
    const t0 = performance.now();
    ctx.drawImage(bitmap, 0, 0, YOLO_SIZE, YOLO_SIZE); // stretch = Vision .scaleFill
    sctx.drawImage(bitmap, 0, 0, 48, 48);
    bitmap.close();
    const img = ctx.getImageData(0, 0, YOLO_SIZE, YOLO_SIZE);
    const t1 = performance.now();
    const feeds = { images: new ort.Tensor('float32', yoloInput(img), [1, 3, YOLO_SIZE, YOLO_SIZE]) };
    let out;
    try {
      out = await session.run(feeds);
    } catch (err) {
      // A GPU driver problem shouldn't stop obstacle detection: fall back to WebAssembly.
      ({ session, backend } = await createSession(modelURL, false));
      self.postMessage({ type: 'backend', backend });
      out = await session.run(feeds);
    }
    const t2 = performance.now();
    const detections = yoloDecode(out.output0.data, 0.25, 0.45);
    out.output0.dispose?.();
    self.postMessage({ type: 'result', id: msg.id, detections, stats: stats(),
      timing: { pre: t1 - t0, infer: t2 - t1, post: performance.now() - t2 } });
  }
};
