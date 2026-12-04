// Familiar People storage: names + face embeddings only (never pictures), encrypted with
// AES-GCM using a non-extractable key kept in this browser's IndexedDB (the web equivalent of
// the iOS app's Keychain-protected file). Nothing is uploaded anywhere.

const DB = 'echosight', STORE = 'kv', VERSION = 1;
export const MODEL_ID = 'sface-2021dec+mirror'; // embeddings from a different model are not comparable

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, VERSION);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function get(key) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const r = db.transaction(STORE).objectStore(STORE).get(key);
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}
async function put(key, value) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
async function del(key) {
  const db = await open();
  return new Promise((resolve) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).delete(key);
    tx.oncomplete = () => resolve();
  });
}

async function key() {
  let k = await get('familiar-key');
  if (!k) {
    k = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    await put('familiar-key', k);
  }
  return k;
}

export const FamiliarStore = {
  /** -> { people: [{id, name, consentAt, samples: [[128 floats]...]}], policy } */
  async load() {
    try {
      const blob = await get('familiar-data');
      if (!blob) return { people: [], policy: null };
      const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: blob.iv }, await key(), blob.data);
      const parsed = JSON.parse(new TextDecoder().decode(plain));
      if (parsed.model !== MODEL_ID) return { people: [], policy: null, reenroll: true };
      return { people: parsed.people ?? [], policy: parsed.policy ?? null };
    } catch {
      return { people: [], policy: null };
    }
  },
  async save(people, policy) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const data = new TextEncoder().encode(JSON.stringify({ model: MODEL_ID, people, policy }));
    const enc = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await key(), data);
    await put('familiar-data', { iv, data: enc });
  },
  async wipe() {
    await del('familiar-data');
    await del('familiar-key');
  },
};
