#!/bin/sh
# Copies the browser libraries into vendor/ so the app is self-hosted and works offline.
set -e
cd "$(dirname "$0")"
rm -rf vendor && mkdir -p vendor/ort vendor/tesseract/core vendor/tesseract/lang vendor/barcode
O=node_modules/onnxruntime-web/dist
cp $O/ort.all.min.mjs $O/ort-wasm-simd-threaded.jsep.mjs $O/ort-wasm-simd-threaded.jsep.wasm \
   $O/ort-wasm-simd-threaded.mjs $O/ort-wasm-simd-threaded.wasm vendor/ort/
cp node_modules/tesseract.js/dist/tesseract.esm.min.js node_modules/tesseract.js/dist/worker.min.js vendor/tesseract/
cp node_modules/tesseract.js-core/tesseract-core*lstm.wasm.js node_modules/tesseract.js-core/tesseract-core*lstm.wasm vendor/tesseract/core/
cp node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz vendor/tesseract/lang/
cat > /tmp/es-barcode-entry.js <<'JS'
import { BarcodeDetector, prepareZXingModule } from 'barcode-detector/ponyfill';
prepareZXingModule({ overrides: { locateFile: (path, prefix) => path.endsWith('.wasm') ? new URL('./' + path, import.meta.url).href : prefix + path } });
export { BarcodeDetector };
JS
cp /tmp/es-barcode-entry.js ./.barcode-entry.js
npx esbuild ./.barcode-entry.js --bundle --format=esm --minify --outfile=vendor/barcode/barcode-detector.js --log-level=warning
rm ./.barcode-entry.js
cp "$(find node_modules -name 'zxing_reader.wasm' | head -1)" vendor/barcode/
du -sh vendor/*
