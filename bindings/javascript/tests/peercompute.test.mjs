import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ESHKOL_CAPSULE_RESULT_SCHEMA,
  ESHKOL_CAPSULE_SCHEMA,
  createEshkolCapsule,
  sha256Hex,
  verifyWasmHeader,
} from '../src/index.js';
import {
  PEERCOMPUTE_ESHKOL_TASK_MODULE,
  executeEshkolCapsule,
  registerEshkolWithPeerCompute,
} from '../src/peercompute.js';

// Minimal valid WebAssembly module exporting `(func (export "add") (param i32 i32) (result i32) (i32.add (local.get 0) (local.get 1)))`
const ADD_WASM_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type: (i32, i32) -> i32
  0x03, 0x02, 0x01, 0x00, // function section: 1 func of type 0
  0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, // export "add" func 0
  0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code: local.get 0, local.get 1, i32.add
]);

test('executes a real compiled WASM closure capsule with SHA-256 provenance verification', async () => {
  assert.equal(verifyWasmHeader(ADD_WASM_BYTES), true);
  const capsule = await createEshkolCapsule({
    mode: 'wasm-closure',
    wasmBytes: ADD_WASM_BYTES,
    entryExport: 'add',
    args: [19, 23],
  });
  assert.equal(capsule.schema, ESHKOL_CAPSULE_SCHEMA);
  assert.equal(capsule.expectedSha256, await sha256Hex(ADD_WASM_BYTES));

  const result = await executeEshkolCapsule(capsule);
  assert.equal(result.schema, ESHKOL_CAPSULE_RESULT_SCHEMA);
  assert.equal(result.admitted, true);
  assert.equal(result.backend, 'wasm-cpu');
  assert.equal(result.output, 42);
  assert.equal(result.inputSha256, capsule.expectedSha256);
  assert.match(result.outputSha256, /^[a-f0-9]{64}$/);
});

test('fails closed on tampered WASM bytes, invalid headers, and exceeded budgets', async () => {
  const capsule = await createEshkolCapsule({
    mode: 'wasm-closure',
    wasmBytes: ADD_WASM_BYTES,
    entryExport: 'add',
    args: [1, 2],
  });

  await assert.rejects(
    executeEshkolCapsule({ ...capsule, expectedSha256: '0'.repeat(64) }),
    /SHA-256 mismatch/,
  );

  assert.throws(() => verifyWasmHeader(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])), /magic header/);

  const overBudget = await executeEshkolCapsule({
    ...capsule,
    requiredMemoryBytes: 512 * 1024 * 1024,
    budget: { vramBudgetBytes: 64 * 1024 * 1024, hostRamBudgetBytes: 64 * 1024 * 1024, maxBufferBytes: 64 * 1024 * 1024 },
  });
  assert.equal(overBudget.admitted, false);
  assert.equal(overBudget.reason, 'peer_budget_exceeded');

  const rejectedByAdmitter = await executeEshkolCapsule(capsule, {
    admitCapsule: async () => ({ admitted: false, reason: 'lease_denied', blockMask: 0x20 }),
  });
  assert.equal(rejectedByAdmitter.admitted, false);
  assert.equal(rejectedByAdmitter.reason, 'lease_denied');
});

test('reports vm-eval backend honestly: webgpu-jspi only when GPU actually dispatches', async () => {
  const cpuVm = {
    eshkolWebGPUStatus: { ok: false, reason: 'JSPI unavailable' },
    eshkolWebGPUBridge: { diagnostics: { dispatchCount: 0 } },
  };
  const cpuRes = await executeEshkolCapsule(
    { mode: 'vm-eval', source: '(+ 20 22)' },
    { vm: cpuVm, vmCall: async () => '42' },
  );
  assert.equal(cpuRes.admitted, true);
  assert.equal(cpuRes.backend, 'wasm-cpu');
  assert.equal(cpuRes.gpuDispatches, 0);
  assert.equal(cpuRes.output, '42');

  const gpuVm = {
    eshkolWebGPUStatus: { ok: true, reason: '' },
    eshkolWebGPUBridge: { diagnostics: { dispatchCount: 3 } },
  };
  const gpuRes = await executeEshkolCapsule(
    { mode: 'vm-eval', source: '(matmul A B)' },
    {
      vm: gpuVm,
      vmCall: async (vm) => {
        vm.eshkolWebGPUBridge.diagnostics.dispatchCount += 2;
        return 'ok';
      },
    },
  );
  assert.equal(gpuRes.admitted, true);
  assert.equal(gpuRes.backend, 'webgpu-jspi');
  assert.equal(gpuRes.gpuDispatches, 2);
});

test('registers cleanly with PeerCompute and handles opaque Uint8Array payloads + AbortSignal', async () => {
  const modules = new Map();
  const id = registerEshkolWithPeerCompute({
    registerBuiltinTaskModule: (name, fn) => modules.set(name, fn),
  });
  assert.equal(id, PEERCOMPUTE_ESHKOL_TASK_MODULE);
  const handler = modules.get(id);

  const b64 = Buffer.from(ADD_WASM_BYTES).toString('base64');
  const opaquePayload = new TextEncoder().encode(
    JSON.stringify({ mode: 'wasm-closure', wasmBytes: b64, entryExport: 'add', args: [7, 8] }),
  );
  const res = await handler(opaquePayload);
  assert.equal(res.admitted, true);
  assert.equal(res.output, 15);

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    handler({ mode: 'wasm-closure', wasmBytes: ADD_WASM_BYTES, entryExport: 'add', args: [1, 1] }, { signal: ac.signal }),
    /aborted/i,
  );
});

test('keeps bindings/javascript/src free of Node.js builtins and Buffer for browser bundling', () => {
  const __dirname = path.dirname(fileURLToPath(import.meta.url));
  for (const file of ['index.js', 'peercompute.js']) {
    const src = fs.readFileSync(path.resolve(__dirname, '../src', file), 'utf8');
    assert.doesNotMatch(src, /from\s+['"]node:/, `${file} must not import node:* builtins`);
    assert.doesNotMatch(src, /\bBuffer\./, `${file} must not reference Node Buffer`);
  }
});
