/**
 * Browser-safe ES6 runtime helpers for executing Eshkol WASM capsules and VM programs.
 *
 * Strictly zero Node.js builtins (`node:*`) and zero `Buffer` references so Vite,
 * browsers, and Web Workers bundle this package without polyfills.
 */

export const ESHKOL_CAPSULE_SCHEMA = 'eshkol.wasm.capsule.v1';
export const ESHKOL_CAPSULE_RESULT_SCHEMA = 'eshkol.wasm.capsule-result.v1';
export const ESHKOL_JS_BINDING_VERSION = '1.4.0';

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d];

/**
 * Compute lowercase hex SHA-256 digest via standard WebCrypto (browser + Node 22+).
 */
export async function sha256Hex(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : typeof input === 'string'
      ? new TextEncoder().encode(input)
      : new Uint8Array(input);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Fail-closed check that `bytes` carries a valid WebAssembly binary module header.
 */
export function verifyWasmHeader(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 8) {
    throw new Error('Invalid Eshkol WASM capsule: expected Uint8Array >= 8 bytes');
  }
  for (let i = 0; i < WASM_MAGIC.length; i += 1) {
    if (bytes[i] !== WASM_MAGIC[i]) {
      throw new Error('Invalid Eshkol WASM capsule: missing \\0asm magic header');
    }
  }
  return true;
}

/**
 * Normalize an incoming WASM source (Uint8Array, ArrayBuffer, or base64 string).
 */
export function normalizeWasmBytes(value) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  }
  if (typeof value === 'string' && value.length > 0 && typeof globalThis.atob === 'function') {
    const raw = globalThis.atob(value);
    const out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) {
      out[i] = raw.charCodeAt(i);
    }
    return out;
  }
  return null;
}

/**
 * Encode an Eshkol task capsule into a canonical descriptor with SHA-256 provenance.
 */
export async function createEshkolCapsule({
  mode = 'wasm-closure',
  source = null,
  wasmBytes = null,
  entryExport = 'main',
  args = [],
  requiredMemoryBytes = null,
  metadata = {},
} = {}) {
  if (mode !== 'wasm-closure' && mode !== 'vm-eval') {
    throw new Error(`Unsupported Eshkol capsule mode: ${String(mode)}`);
  }
  if (mode === 'vm-eval') {
    if (typeof source !== 'string' || !source.trim()) {
      throw new Error('vm-eval capsule requires a non-empty Eshkol source string');
    }
    const sourceSha256 = await sha256Hex(source);
    return {
      schema: ESHKOL_CAPSULE_SCHEMA,
      mode,
      source,
      expectedSha256: sourceSha256,
      requiredMemoryBytes: requiredMemoryBytes ?? Math.max(4 * 1024 * 1024, source.length * 64),
      metadata: { ...metadata },
    };
  }
  const bytes = normalizeWasmBytes(wasmBytes);
  verifyWasmHeader(bytes);
  const wasmSha256 = await sha256Hex(bytes);
  return {
    schema: ESHKOL_CAPSULE_SCHEMA,
    mode,
    wasmBytes: bytes,
    entryExport: String(entryExport || 'main'),
    args: Array.isArray(args) ? [...args] : [],
    expectedSha256: wasmSha256,
    requiredMemoryBytes: requiredMemoryBytes ?? Math.max(65536, bytes.byteLength * 4),
    metadata: { ...metadata },
  };
}

/**
 * Instantiate and run a self-contained compiled Eshkol WASM closure with SHA-256 verification.
 */
export async function runEshkolWasmClosure({
  wasmBytes,
  entryExport = 'main',
  args = [],
  expectedSha256 = null,
  imports = {},
}) {
  const bytes = normalizeWasmBytes(wasmBytes);
  verifyWasmHeader(bytes);
  const actualSha256 = await sha256Hex(bytes);
  if (expectedSha256 && String(expectedSha256).toLowerCase() !== actualSha256) {
    throw new Error(
      `Eshkol WASM capsule SHA-256 mismatch: expected ${expectedSha256}, got ${actualSha256}`,
    );
  }
  if (!Array.isArray(args)) {
    throw new TypeError('args must be an array of numeric WASM arguments');
  }
  for (let i = 0; i < args.length; i += 1) {
    const v = args[i];
    if (typeof v !== 'number' && typeof v !== 'bigint') {
      throw new TypeError(`WASM argument at index ${i} must be a number or bigint`);
    }
    if (typeof v === 'number' && !Number.isFinite(v)) {
      throw new RangeError(`WASM argument at index ${i} must be finite`);
    }
  }
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  const fn = instance.exports?.[entryExport];
  if (typeof fn !== 'function') {
    throw new Error(`Eshkol WASM capsule missing exported function "${entryExport}"`);
  }
  const rawResult = fn(...args);
  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const serializedOut = JSON.stringify(typeof rawResult === 'bigint' ? rawResult.toString() : rawResult ?? null);
  const outputSha256 = await sha256Hex(serializedOut);
  return {
    backend: 'wasm-cpu',
    inputSha256: actualSha256,
    output: rawResult,
    outputSha256,
    elapsedMs: Math.max(0, t1 - t0),
  };
}

/**
 * Evaluate Eshkol source against an active Eshkol VM instance (created via `web/eshkol-webgpu.js`
 * `openVm(...)`) and report the actual executed backend honestly.
 */
export async function runEshkolVmEval({
  vm,
  vmCall,
  source,
  expectedSha256 = null,
}) {
  if (typeof source !== 'string' || !source.trim()) {
    throw new Error('vm-eval requires a non-empty Eshkol source string');
  }
  if (!vm || typeof vmCall !== 'function') {
    throw new Error('vm-eval requires an initialized Eshkol VM instance and vmCall helper');
  }
  const actualSha256 = await sha256Hex(source);
  if (expectedSha256 && String(expectedSha256).toLowerCase() !== actualSha256) {
    throw new Error(
      `Eshkol source SHA-256 mismatch: expected ${expectedSha256}, got ${actualSha256}`,
    );
  }
  const bridge = vm.eshkolWebGPUBridge || null;
  const beforeDispatches = Number(bridge?.diagnostics?.dispatchCount ?? 0);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const output = await vmCall(vm, 'repl_eval', source);
  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const afterDispatches = Number(bridge?.diagnostics?.dispatchCount ?? beforeDispatches);
  const gpuDispatches = Math.max(0, afterDispatches - beforeDispatches);
  const webgpuActive = Boolean(vm.eshkolWebGPUStatus?.ok && gpuDispatches > 0);
  const outputSha256 = await sha256Hex(String(output ?? ''));
  return {
    backend: webgpuActive ? 'webgpu-jspi' : 'wasm-cpu',
    gpuDispatches,
    webgpuStatus: vm.eshkolWebGPUStatus || { ok: false, reason: 'unavailable' },
    inputSha256: actualSha256,
    output,
    outputSha256,
    elapsedMs: Math.max(0, t1 - t0),
  };
}

export {
  ULG_ESHKOL_SERVICE_MANIFEST,
  validateUlgTaskCapsule,
  createUlgEshkolService,
} from "./ulg_service.js";
