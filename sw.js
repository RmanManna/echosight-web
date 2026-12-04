// EchoSight service worker:
// 1. Caches the app and models so it works offline after the first visit.
// 2. Adds cross-origin isolation headers (COOP/COEP), which static hosts like GitHub Pages
//    can't set, so WebAssembly can use several CPU threads (2-4x faster detection).
const VERSION = 'echosight-v1';
const PRECACHE = [
  './', 'index.html', 'css/app.css', 'manifest.webmanifest', 'icons/icon-192.png',
  'js/app.js', 'js/output.js', 'js/familiar.js', 'js/services.js',
  'js/core/geometry.js', 'js/core/phrasebook.js', 'js/core/alertEngine.js', 'js/core/scene.js',
  'js/core/helpers.js', 'js/core/voiceCommand.js', 'js/core/face.js',
  'js/vision/yolo.js', 'js/vision/facePipeline.js',
  'js/workers/runtime.js', 'js/workers/detector.worker.js', 'js/workers/face.worker.js',
  'models/yolov8n.onnx',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

function isolate(response) {
  if (!response || response.status === 0 || response.type === 'opaque') return response;
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // network as usual (e.g. "where am I" lookup)
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  e.respondWith((async () => {
    const cache = await caches.open(VERSION);
    const isPage = req.mode === 'navigate';
    // Pages and code: network first (fresh updates), cache when offline.
    // Models and libraries: cache first (large, versioned with the app).
    const big = /\/(models|vendor)\//.test(url.pathname);
    if (big) {
      const hit = await cache.match(req, { ignoreSearch: true });
      if (hit) return isolate(hit);
      const res = await fetch(req);
      if (res.ok) cache.put(req, res.clone());
      return isolate(res);
    }
    try {
      const res = await fetch(req);
      if (res.ok) cache.put(req, res.clone());
      return isolate(res);
    } catch {
      const hit = await cache.match(isPage ? 'index.html' : req, { ignoreSearch: true });
      return isolate(hit) ?? new Response('Offline', { status: 503 });
    }
  })());
});
