# `@tsotchkecorp/eshkol-wasm`

Browser-safe ES6 WebAssembly/WebGPU capsule runtime and PeerCompute worker task adapter for Eshkol.

## Why this package exists

Keeps Eshkol's WASM execution, SHA-256 capsule provenance checks, honest WebGPU-vs-CPU VM reporting, and PeerCompute `ComputeManager` registration cleanly inside Eshkol (zero `node:*` imports, zero `Buffer`, zero Eshkol host fixtures inside `peercompute/core`).

## Usage

### Registering with PeerCompute

```js
import { registerEshkolWithPeerCompute } from '@tsotchkecorp/eshkol-wasm/peercompute';
import { registerBuiltinTaskModule } from 'peercompute/core';

registerEshkolWithPeerCompute({ registerBuiltinTaskModule });
```

### Executing a compiled Eshkol WASM closure with provenance checks

```js
import { createEshkolCapsule } from '@tsotchkecorp/eshkol-wasm';
import { executeEshkolCapsule } from '@tsotchkecorp/eshkol-wasm/peercompute';

const capsule = await createEshkolCapsule({
  mode: 'wasm-closure',
  wasmBytes,
  entryExport: 'step',
  args: [1, 2],
});

const result = await executeEshkolCapsule(capsule);
// { admitted: true, backend: 'wasm-cpu', inputSha256, output, outputSha256, elapsedMs }
```

### Evaluating Eshkol source with `web/eshkol-webgpu.js`

```js
import { executeEshkolCapsule } from '@tsotchkecorp/eshkol-wasm/peercompute';

const result = await executeEshkolCapsule(
  { mode: 'vm-eval', source: '(+ 20 22)' },
  { vm, vmCall: EshkolWebGPU.vmCall },
);
// Honestly reports backend: 'webgpu-jspi' ONLY when WebGPU + JSPI actually dispatched GPU work;
// otherwise reports backend: 'wasm-cpu'.
```

## Testing

```bash
cd bindings/javascript
npm test
```
