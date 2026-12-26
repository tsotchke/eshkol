import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import {
  ULG_ESHKOL_SERVICE_MANIFEST,
  validateUlgTaskCapsule,
  createUlgEshkolService,
} from "../src/ulg_service.js";

const FIXTURE_CAPSULE = {
  taskId: "fixture-eshkol-closure-derive-001",
  rootTaskId: "fixture-eshkol-closure-derive-001",
  serviceId: "eshkol",
  taskKind: "eshkol.closure.derive",
  inputs: [
    {
      tensorId: "rho-grid",
      dtype: "f32",
      shape: [16],
      layout: "row-major",
      source: "hot",
    },
  ],
  outputs: [
    {
      artifactKind: "closure",
      artifactSchema: "closure_artifact.schema.json",
    },
  ],
  unitsHash: "ulg:fixture-units-v0.5",
  inputHash: "ulg:fixture-input-eshkol-001",
  methodHash: "ulg:fixture-method-eshkol-001",
  deterministicSeed: "fixture-seed-v0.5",
  resources: {
    childWorkers: 2,
    gpu: "optional",
    wasmMemoryBytes: 8388608,
    gpuMemoryBytes: 4194304,
    priority: "simulation",
  },
};

test("ULG eshkol.closure.derive executes, stamps provenance, and serves warm cache hits", async () => {
  const svc = createUlgEshkolService({ maxWarmEntries: 4 });
  assert.equal(svc.manifest.serviceId, "eshkol");
  assert.deepEqual(svc.manifest.taskKinds, ["eshkol.closure.derive"]);

  const r1 = await svc.executeCapsule(FIXTURE_CAPSULE);
  assert.equal(r1.warmCacheHit, false);
  assert.equal(r1.provenance.sourceService, "eshkol");
  assert.equal(r1.provenance.methodHash, FIXTURE_CAPSULE.methodHash);
  assert.equal(r1.provenance.inputHash, FIXTURE_CAPSULE.inputHash);
  assert.match(r1.artifactSha256, /^[0-9a-f]{64}$/);

  const r2 = await svc.executeCapsule({ ...FIXTURE_CAPSULE, taskId: "fixture-002" });
  assert.equal(r2.warmCacheHit, true);
  assert.equal(r2.artifactSha256, r1.artifactSha256);
  assert.equal(r2.taskId, "fixture-002");
  assert.deepEqual(svc.stats(), { size: 1, maxWarmEntries: 4, hits: 1, misses: 1 });
});

test("ULG task capsule validation fails closed on bad service, dtype, or memory limits", () => {
  assert.throws(
    () => validateUlgTaskCapsule({ ...FIXTURE_CAPSULE, serviceId: "moonlab" }),
    /serviceId mismatch/
  );
  assert.throws(
    () => validateUlgTaskCapsule({
      ...FIXTURE_CAPSULE,
      inputs: [{ tensorId: "x", dtype: "int128", shape: [4], layout: "row-major" }],
    }),
    /Unsupported ULG input dtype/
  );
  assert.throws(
    () => validateUlgTaskCapsule({
      ...FIXTURE_CAPSULE,
      resources: { wasmMemoryBytes: ULG_ESHKOL_SERVICE_MANIFEST.resources.maxWasmMemoryBytes + 1 },
    }),
    /exceeds manifest limit/
  );
});

test("ulg_service.js stays browser-safe with zero Node.js builtins", () => {
  const src = readFileSync(resolve(import.meta.dirname, "../src/ulg_service.js"), "utf8");
  assert.doesNotMatch(src, /from\s+["']node:/);
  assert.doesNotMatch(src, /\bBuffer\b/);
});
