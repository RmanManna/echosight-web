import ort from 'onnxruntime-node';
import fs from 'node:fs';
import { yunetInput, yunetDecode, alignCrop, sfaceInput, sharpness, captureQuality } from '../js/vision/facePipeline.js';
import { normalize, cosine } from '../js/core/face.js';
const ref = JSON.parse(fs.readFileSync('test/ref.json'));
const img = { data: new Uint8ClampedArray(fs.readFileSync('test/img.rgba')), width: ref.w, height: ref.h };
const yunet = await ort.InferenceSession.create('models/yunet.onnx');
const sface = await ort.InferenceSession.create('models/sface.onnx');
const { tensor, scale } = yunetInput(img);
const out = await yunet.run({ input: new ort.Tensor('float32', tensor, [1, 3, 640, 640]) });
const faces = yunetDecode(out, scale, 0.7, 0.3);
console.log('JS faces', faces.length, faces.map((f) => f.score.toFixed(3)));
let worst = 1;
for (const f of faces) {
  const r = ref.faces.reduce((a, b) => (Math.abs(b.box[0] - f.x) < Math.abs(a.box[0] - f.x) ? b : a));
  const lmErr = Math.max(...f.raw.flat().map((v, i) => Math.abs(v - r.kps[i])));
  const al = alignCrop(img, f.landmarks);
  const e = (await sface.run({ data: new ort.Tensor('float32', sfaceInput(al.crop), [1, 3, 112, 112]) })).fc1.data;
  const cos = cosine(normalize(Array.from(e)), normalize(r.feat));
  worst = Math.min(worst, cos);
  console.log(`face score ${f.score.toFixed(3)} vs ${r.score.toFixed(3)}  max landmark diff ${lmErr.toFixed(2)}px  residual ${al.residual.toFixed(2)}  sharp ${sharpness(al.crop).toFixed(0)}  quality ${captureQuality(f.score, sharpness(al.crop), al.residual).toFixed(2)}  cosine(JS, OpenCV) ${cos.toFixed(6)}`);
}
// Different faces must not match each other.
if (faces.length >= 2) {
  const em = [];
  for (const f of faces) { const al = alignCrop(img, f.landmarks); em.push(normalize(Array.from((await sface.run({ data: new ort.Tensor('float32', sfaceInput(al.crop), [1,3,112,112]) })).fc1.data))); }
  console.log('cosine between the two different people', cosine(em[0], em[1]).toFixed(3));
}
process.exit(worst > 0.99 && faces.length === ref.faces.length ? 0 : 1);
