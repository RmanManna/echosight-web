import cv2, numpy as np, json, sys
img = cv2.imread(sys.argv[1])  # BGR
h, w = img.shape[:2]
S = 640; s = min(S/w, S/h)
rw, rh = round(w*s), round(h*s)
pad = np.zeros((S, S, 3), np.uint8); pad[:rh, :rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
det = cv2.FaceDetectorYN.create('../models/yunet.onnx', '', (S, S), 0.7, 0.3, 5000)
_, faces = det.detect(pad)
rec = cv2.FaceRecognizerSF.create('../models/sface.onnx', '')
out = []
for f in (faces if faces is not None else []):
    f = f.copy(); f[:14] /= s
    crop = rec.alignCrop(img, f)
    feat = rec.feature(crop).flatten()
    out.append({'box': f[:4].tolist(), 'kps': f[4:14].tolist(), 'score': float(f[14]), 'feat': feat.tolist()})
rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
rgba.tofile('img.rgba'); json.dump({'w': w, 'h': h, 'faces': out}, open('ref.json', 'w'))
print(len(out), 'faces', [round(o['score'],3) for o in out])
