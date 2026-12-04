# EchoSight (web)

The browser version of the EchoSight iPhone app: it uses your phone's camera to say what's
ahead, how far away it is and which side it's on. Open the site, tap **Start EchoSight**, and allow
the camera. Works in Safari (iPhone/iPad) and Chrome (Android/desktop). After the first visit it
works offline.

**EchoSight is an aid, not a replacement for a cane or guide dog. It has not been tested with blind
or low-vision users.**

## What it does

- Obstacle guidance: YOLOv8n object detection (80 everyday object types), direction (left, ahead,
  right), distance estimated from object size, and the same alert rules as the iOS app (pace,
  grouping, "Stop." warnings, people or vehicles coming toward you, crossing signals).
- Direction sounds in stereo (best with headphones), plus vibration where the browser allows it.
- Voice commands, or typed commands: what's around me, what's ahead, describe the scene, find the
  chair (with a guiding beacon), find the restroom sign, read this, scan the code, what bill is this,
  what color is this, are the lights on, where am I, remember this as…, take me to…, directions to…,
  quiet mode, repeat, help, tutorial.
- **Familiar People** (opt-in, consent-based): YuNet face detection + SFace face recognition,
  "Someone saved as Mom may be nearby." Faces are stored as encrypted numbers in this browser only.
- Covered-camera warning, fall detection (asks if you're okay), Spanish alerts (draft).

## Differences from the iPhone app

| iPhone app | Web version |
|---|---|
| LiDAR / IR depth: walls, head-height obstacles, unknown obstacles | Not available in browsers. Distances come from object size (as on iPhones without LiDAR) |
| Glasses (Bluetooth, vibration motors) | Not supported (iPhone browsers have no Bluetooth) |
| Vibration on iPhone | iPhone browsers don't allow vibration, so direction sounds are used instead. Android vibrates |
| Indoor "remember this place" (ARKit) | GPS-based, outdoors, accurate to about 5–15 m |
| Apple Intelligence free-form questions | Simple rule-based answers |
| Apple Watch app, widgets, Siri | Not available |

## Privacy

Camera frames are processed in the browser and never uploaded. "Where am I" sends your
coordinates to a reverse-geocoding service (BigDataCloud), and voice commands use the browser's
speech recognition, which may use Apple's or Google's servers.

## Models and licences

- YOLOv8n, Ultralytics, AGPL-3.0: `models/yolov8n.onnx`. This repository is public to comply.
- YuNet (OpenCV Zoo), MIT: `models/yunet.onnx`, `models/YUNET-LICENSE.txt`
- SFace (OpenCV Zoo), Apache-2.0: `models/sface.onnx`, `models/SFACE-LICENSE.txt`
- ONNX Runtime Web (MIT), Tesseract.js (Apache-2.0), barcode-detector / zxing-wasm (MIT / Apache-2.0)

## Development

```sh
npm install && ./build-vendor.sh      # copy the libraries into vendor/
python3 -m http.server 8765           # then open http://localhost:8765
node test/yolo.test.js                # JS YOLO decoding vs. Python reference
node test/face.test.js                # JS face pipeline vs. OpenCV (needs test/img.rgba from test/ref_face.py)
```
Open `test/harness.html` for an in-browser check of detection, faces, OCR and barcodes.
