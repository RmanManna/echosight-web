import cv2, numpy as np, onnxruntime as ort, json, sys
img = cv2.imread(sys.argv[1]); h, w = img.shape[:2]
r = cv2.cvtColor(cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGBA)
r.tofile('test/yolo640.rgba')
x = r[:, :, :3].astype(np.float32).transpose(2, 0, 1)[None] / 255
out = ort.InferenceSession('models/yolov8n.onnx').run(None, {'images': x})[0][0]
boxes, scores = out[:4].T, out[4:].T
cls = scores.argmax(1); conf = scores.max(1); m = conf >= 0.25
b = boxes[m]; xywh = np.c_[b[:, 0]-b[:, 2]/2, b[:, 1]-b[:, 3]/2, b[:, 2], b[:, 3]]
idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf[m].tolist(), cls[m].tolist(), 0.25, 0.45)
names = ['person','bicycle','car','motorcycle','airplane','bus']
res = sorted([(int(cls[m][i]), round(float(conf[m][i]), 3)) for i in np.array(idx).flatten()], key=lambda t: -t[1])
print(res); json.dump(res, open('test/yolo_ref.json', 'w'))
