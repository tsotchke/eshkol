/**
 * PeerCompute opaque-capsule worker adapter for `@tsotchkecorp/eshkol-wasm`.
 *
 * Allows PeerCompute applications and ULG to register Eshkol WASM/WebGPU evaluation
 * onto `ComputeManager` / `registerBuiltinTaskModule` without embedding Eshkol-specific
 * host fixtures or domain schemas inside `peercompute/core`.
 *
 * Browser-safe: zero `node:*` imports and zero `Buffer` references.
 */

import {
  ESHKOL_CAPSULE_RESULT_SCHEMA,
  ESHKOL_JS_BINDING_VERSION,
  normalizeWasmBytes,
  runEshkolVmEval,
  runEshkolWasmClosure,
} from './index.js';

export const PEERCOMPUTE_ESHKOL_TASK_MODULE = 'eshkol:wasm-capsule';

export const DEFAULT_ESHKOL_PEER_BUDGET = Object.freeze({
  vramBudgetBytes: 512 * 1024 * 1024,
  hostRamBudgetBytes: 1024 * 1024 * 1024,
  maxBufferBytes: 256 * 1024 * 1024,
});

function isNonNegativeSafeInteger(value) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function resolveBudget(request, options) {
  const merged = {
    ...DEFAULT_ESHKOL_PEER_BUDGET,
    ...(options.defaultBudget || {}),
    ...(request?.peerCaps || {}),
    ...(request?.budget || {}),
  };
  if (
    !isNonNegativeSafeInteger(merged.vramBudgetBytes) ||
    !isNonNegativeSafeInteger(merged.hostRamBudgetBytes) ||
    !isNonNegativeSafeInteger(merged.maxBufferBytes)
  ) {
    return null;
  }
  return merged;
}

function estimateRequiredBytes(request) {
  if (request?.requiredMemoryBytes !== undefined && request?.requiredMemoryBytes !== null) {
    return Number(request.requiredMemoryBytes);
  }
  const bytes = normalizeWasmBytes(request?.wasmBytes);
  if (bytes) {
    return Math.max(65536, bytes.byteLength * 4);
  }
  if (typeof request?.source === 'string') {
    return Math.max(4 * 1024 * 1024, request.source.length * 64);
  }
  return Number.POSITIVE_INFINITY;
}

/**
 * Execute an Eshkol WASM closure or VM expression capsule with fail-closed
 * memory budget admission and SHA-256 input/output provenance digests.
 */
export async function executeEshkolCapsule(request, options = {}) {
  const version = options.version || ESHKOL_JS_BINDING_VERSION;
  const mode = request?.mode || (request?.wasmBytes ? 'wasm-closure' : 'vm-eval');
  if (mode !== 'wasm-closure' && mode !== 'vm-eval') {
    return {
      schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
      admitted: false,
      reason: 'unsupported_capsule_mode',
      version,
      mode: String(mode),
    };
  }

  const requiredBytes = estimateRequiredBytes(request);
  if (!Number.isSafeInteger(requiredBytes) || requiredBytes <= 0) {
    return {
      schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
      admitted: false,
      reason: 'invalid_memory_estimate',
      version,
      mode,
      requiredBytes,
    };
  }

  const budget = resolveBudget(request, options);
  if (!budget) {
    return {
      schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
      admitted: false,
      reason: 'invalid_peer_budget',
      version,
      mode,
      requiredBytes,
    };
  }

  if (typeof options.admitCapsule === 'function') {
    const decision = await options.admitCapsule({
      mode,
      requiredBytes,
      requiredVramBytes: requiredBytes,
      requiredBufferBytes: requiredBytes,
      budget,
    });
    if (!decision || decision.admitted !== true) {
      return {
        schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
        admitted: false,
        reason: decision?.reason || 'admission_rejected',
        blockMask: decision?.blockMask ?? 0x20,
        version,
        mode,
        requiredBytes,
      };
    }
  } else if (
    requiredBytes > budget.hostRamBudgetBytes ||
    requiredBytes > budget.maxBufferBytes
  ) {
    return {
      schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
      admitted: false,
      reason: 'peer_budget_exceeded',
      blockMask: requiredBytes > budget.maxBufferBytes ? 0x40 : 0x20,
      version,
      mode,
      requiredBytes,
    };
  }

  if (mode === 'wasm-closure') {
    const exec = await runEshkolWasmClosure({
      wasmBytes: request.wasmBytes,
      entryExport: request.entryExport || 'main',
      args: request.args || [],
      expectedSha256: request.expectedSha256 || null,
      imports: request.imports || options.wasmImports || {},
    });
    return {
      schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
      admitted: true,
      version,
      mode,
      requiredBytes,
      ...exec,
    };
  }

  const vmProvider = options.getVm || (() => ({ vm: options.vm, vmCall: options.vmCall }));
  const resolved = await vmProvider();
  const exec = await runEshkolVmEval({
    vm: resolved?.vm,
    vmCall: resolved?.vmCall,
    source: request.source,
    expectedSha256: request.expectedSha256 || null,
  });
  return {
    schema: ESHKOL_CAPSULE_RESULT_SCHEMA,
    admitted: true,
    version,
    mode,
    requiredBytes,
    ...exec,
  };
}

function decodePayload(payload) {
  if (payload instanceof Uint8Array) {
    const text = new TextDecoder('utf-8', { fatal: true }).decode(payload);
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== 'object') {
      throw new Error('Decoded Eshkol opaque task payload must be a JSON object');
    }
    return parsed;
  }
  if (!payload || typeof payload !== 'object') {
    throw new TypeError('Eshkol task payload must be an object or UTF-8 JSON Uint8Array');
  }
  return payload;
}

/**
 * Create a PeerCompute `ComputeManager` / `registerBuiltinTaskModule` task handler.
 */
export function createPeerComputeEshkolTaskHandler(defaults = {}) {
  return async function eshkolPeerComputeTaskHandler(payload, context = {}) {
    if (context?.signal?.aborted) {
      throw new Error('Eshkol WASM capsule task aborted before execution');
    }
    const request = decodePayload(payload);
    const mergedRequest = context?.budget
      ? { ...request, budget: { ...context.budget, ...(request.budget || {}) } }
      : request;
    return executeEshkolCapsule(mergedRequest, defaults);
  };
}

/**
 * Register `@tsotchkecorp/eshkol-wasm/peercompute` onto a PeerCompute core registry
 * (`registerBuiltinTaskModule`) or `ComputeManager` (`registerTaskModule`).
 */
export function registerEshkolWithPeerCompute(registry, options = {}) {
  const moduleId = options.moduleId || PEERCOMPUTE_ESHKOL_TASK_MODULE;
  const handler = createPeerComputeEshkolTaskHandler(options);
  if (typeof registry?.registerBuiltinTaskModule === 'function') {
    registry.registerBuiltinTaskModule(moduleId, handler);
    return moduleId;
  }
  if (typeof registry?.registerTaskModule === 'function') {
    registry.registerTaskModule(moduleId, handler);
    return moduleId;
  }
  throw new TypeError(
    'Registry must expose registerBuiltinTaskModule(id, handler) or registerTaskModule(id, handler)',
  );
}
