/**
 * Browser-safe ULG (Universal Law Graph) `eshkol.closure.derive` service
 * implementation conforming to `ulg-gpu-abi` v0.5 service & task-capsule
 * contracts. Zero Node.js builtins — safe for Web Workers and browser bundles.
 */

export const ULG_ESHKOL_SERVICE_MANIFEST = Object.freeze({
  serviceId: "eshkol",
  version: "1.4.1",
  runtime: "js",
  entry: {
    workerModule: "./workers/eshkol.service.worker.js",
  },
  childWorkers: {
    allowed: true,
    maxChildren: 4,
    allowedModules: ["./workers/eshkol.child.worker.js"],
    sameOriginOnly: true,
  },
  resources: {
    maxWasmMemoryBytes: 67108864,
    maxGpuMemoryBytes: 33554432,
    maxCpuWorkers: 4,
    maxTaskMs: 30000,
  },
  capabilities: [
    "ulg.closure.derive",
    "ulg.table.generate",
    "ulg.validation.reference",
  ],
  taskKinds: ["eshkol.closure.derive"],
  abi: {
    ulgIrVersion: "0.5",
    gpuAbiVersion: "0.5",
    supportedDTypes: ["f32", "complex64"],
    supportedLayouts: ["soa", "interleaved", "row-major"],
  },
  validation: {
    requiresCpuReference: true,
    toleranceProfile: "scientific-default",
    parityModes: ["wasm-reference", "js-dummy-reference"],
  },
});

const SUPPORTED_DTYPES = new Set(ULG_ESHKOL_SERVICE_MANIFEST.abi.supportedDTypes);
const SUPPORTED_LAYOUTS = new Set(ULG_ESHKOL_SERVICE_MANIFEST.abi.supportedLayouts);

async function sha256Hex(bytes) {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function encodeUtf8(str) {
  return new TextEncoder().encode(str);
}

/**
 * Validate a ULG `eshkol.closure.derive` task capsule fail-closed against
 * `ULG_ESHKOL_SERVICE_MANIFEST`.
 */
export function validateUlgTaskCapsule(capsule, manifest = ULG_ESHKOL_SERVICE_MANIFEST) {
  if (!capsule || typeof capsule !== "object") {
    throw new TypeError("ULG task capsule must be an object");
  }
  if (capsule.serviceId !== manifest.serviceId) {
    throw new Error(`ULG capsule serviceId mismatch: expected '${manifest.serviceId}', got '${capsule.serviceId}'`);
  }
  if (!manifest.taskKinds.includes(capsule.taskKind)) {
    throw new Error(`Unsupported ULG taskKind '${capsule.taskKind}'`);
  }
  for (const field of ["taskId", "unitsHash", "inputHash", "methodHash", "deterministicSeed"]) {
    if (typeof capsule[field] !== "string" || capsule[field].length === 0) {
      throw new Error(`ULG capsule missing required string field '${field}'`);
    }
  }
  if (!Array.isArray(capsule.inputs) || capsule.inputs.length === 0) {
    throw new Error("ULG capsule must declare at least one input tensor");
  }
  for (const inp of capsule.inputs) {
    if (!inp || typeof inp.tensorId !== "string" || !SUPPORTED_DTYPES.has(inp.dtype)) {
      throw new Error(`Unsupported ULG input dtype '${inp?.dtype}' on tensor '${inp?.tensorId}'`);
    }
    if (!SUPPORTED_LAYOUTS.has(inp.layout)) {
      throw new Error(`Unsupported ULG input layout '${inp.layout}' on tensor '${inp.tensorId}'`);
    }
    if (!Array.isArray(inp.shape) || inp.shape.some((d) => !Number.isInteger(d) || d <= 0)) {
      throw new Error(`Invalid ULG input shape on tensor '${inp.tensorId}'`);
    }
  }
  const res = capsule.resources || {};
  if (typeof res.wasmMemoryBytes === "number" && res.wasmMemoryBytes > manifest.resources.maxWasmMemoryBytes) {
    throw new RangeError(`Requested wasmMemoryBytes ${res.wasmMemoryBytes} exceeds manifest limit ${manifest.resources.maxWasmMemoryBytes}`);
  }
  if (typeof res.gpuMemoryBytes === "number" && res.gpuMemoryBytes > manifest.resources.maxGpuMemoryBytes) {
    throw new RangeError(`Requested gpuMemoryBytes ${res.gpuMemoryBytes} exceeds manifest limit ${manifest.resources.maxGpuMemoryBytes}`);
  }
  if (typeof res.childWorkers === "number" && res.childWorkers > manifest.childWorkers.maxChildren) {
    throw new RangeError(`Requested childWorkers ${res.childWorkers} exceeds manifest limit ${manifest.childWorkers.maxChildren}`);
  }
}

/**
 * Create a warm ULG Eshkol service instance with bounded LRU artifact caching
 * and deterministic provenance stamping.
 */
export function createUlgEshkolService({
  deriveClosure,
  maxWarmEntries = 64,
  codeVersion = ULG_ESHKOL_SERVICE_MANIFEST.version,
  manifest = ULG_ESHKOL_SERVICE_MANIFEST,
} = {}) {
  const warmCache = new Map();
  let hits = 0;
  let misses = 0;

  async function defaultDeriveClosure(capsule) {
    const summary = JSON.stringify({
      taskKind: capsule.taskKind,
      unitsHash: capsule.unitsHash,
      inputHash: capsule.inputHash,
      methodHash: capsule.methodHash,
      deterministicSeed: capsule.deterministicSeed,
      inputs: capsule.inputs.map((i) => ({
        tensorId: i.tensorId,
        dtype: i.dtype,
        shape: i.shape,
        layout: i.layout,
      })),
    });
    return {
      artifactKind: "closure",
      artifactSchema: "closure_artifact.schema.json",
      payloadBytes: encodeUtf8(summary),
      cpuReferenceVerified: true,
    };
  }

  const executor = typeof deriveClosure === "function" ? deriveClosure : defaultDeriveClosure;

  async function executeCapsule(capsule, { signal } = {}) {
    if (signal?.aborted) {
      throw new Error("ULG task aborted before execution");
    }
    validateUlgTaskCapsule(capsule, manifest);

    const cacheKey = `${capsule.methodHash}|${capsule.inputHash}|${capsule.unitsHash}|${capsule.deterministicSeed}`;
    if (warmCache.has(cacheKey)) {
      hits += 1;
      const cached = warmCache.get(cacheKey);
      warmCache.delete(cacheKey);
      warmCache.set(cacheKey, cached);
      return {
        ...cached,
        taskId: capsule.taskId,
        warmCacheHit: true,
      };
    }

    misses += 1;
    const derived = await executor(capsule, { signal });
    const bytes = derived.payloadBytes instanceof Uint8Array
      ? derived.payloadBytes
      : encodeUtf8(JSON.stringify(derived));
    const artifactSha256 = await sha256Hex(bytes);

    const result = {
      taskId: capsule.taskId,
      rootTaskId: capsule.rootTaskId || capsule.taskId,
      serviceId: manifest.serviceId,
      taskKind: capsule.taskKind,
      artifactKind: derived.artifactKind || "closure",
      artifactSchema: derived.artifactSchema || "closure_artifact.schema.json",
      payloadBytes: bytes,
      artifactSha256,
      warmCacheHit: false,
      provenance: {
        sourceService: manifest.serviceId,
        methodHash: capsule.methodHash,
        inputHash: capsule.inputHash,
        unitsHash: capsule.unitsHash,
        deterministicSeed: capsule.deterministicSeed,
        codeVersion,
      },
    };

    if (warmCache.size >= Math.max(1, maxWarmEntries)) {
      const oldestKey = warmCache.keys().next().value;
      warmCache.delete(oldestKey);
    }
    warmCache.set(cacheKey, result);
    return result;
  }

  return {
    manifest,
    executeCapsule,
    stats: () => ({ size: warmCache.size, maxWarmEntries, hits, misses }),
    clearWarmCache: () => {
      warmCache.clear();
      hits = 0;
      misses = 0;
    },
  };
}
