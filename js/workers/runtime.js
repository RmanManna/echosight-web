// Shared ONNX Runtime setup for the workers: WebGPU when the browser has it, otherwise
// multi-threaded WebAssembly (when the page is cross-origin isolated) or single-threaded.
import * as ort from '../../vendor/ort/ort.all.min.mjs';

ort.env.wasm.wasmPaths = new URL('../../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.logLevel = 'error';

export async function createSession(url, preferGPU = true) {
  const attempts = [];
  if (preferGPU && 'gpu' in navigator) attempts.push(['webgpu']);
  attempts.push(['wasm']);
  let lastError;
  for (const eps of attempts) {
    try {
      const session = await ort.InferenceSession.create(url, { executionProviders: eps, graphOptimizationLevel: 'all' });
      return { session, backend: eps[0] === 'webgpu' ? 'WebGPU' : `WebAssembly${ort.env.wasm.numThreads > 1 ? ` ×${ort.env.wasm.numThreads} threads` : ''}` };
    } catch (e) {
      lastError = e;
    }
  }
  throw lastError;
}

export { ort };
