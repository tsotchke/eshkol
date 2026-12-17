# Object identity across a region exit

This opt-in conformance test exercises the behavior reported in #1007.
A store into a longer-lived container should preserve the identity of the
stored object and every subsequent update visible through its aliases.

## Replay

Build `eshkol-run`, the standard library and `eshkol-vm-standalone-test`.
Run from the repository root with Python 3 and a native linker.

```sh
export ESHKOL_PATH="$PWD/lib" ESHKOL_LIB_DIR="$PWD/lib" ESHKOL_JIT_CACHE=0
(cd build && python3 -B ../repro/region-identity/replay.py --compiler "$PWD/eshkol-run")
```

Use `--vm PATH` if the hosted VM executable is elsewhere. The driver
enables arena poisoning at execution, uses temporary binaries and checks
22 distinct named observations and the final failure count for each route.
It returns zero only when all three engines pass. A missing route,
compilation error or incomplete transcript also fails. This reproducer
is intentionally outside the default CTest suite while #1007 remains open.

## What to inspect

| Cases | Observation |
|---|---|
| 1–2 | A vector update through either alias is visible through the other. |
| 3–4 | Two stores, or a store and the region result, retain one identity. |
| 5–6 | Pair mutation and a reference inside a stored vector remain visible. |
| 7 | The same operation without an explicit region provides a control. |
| 8–10 | Loop reuse, a mutable list tail and nested regions preserve sharing. |
| 11 | A later immediate value survives an earlier pointer store. |
| 12–14 | Two aliases agree across ordinary and nonlocal exits. |
| 15 | The last update survives 1,000 loop iterations. |

For case 1 the young vector starts at 1. After storing it, the program
updates it to 2 through the original reference. The correct triple is
`(2 2 #t)`. A result of `(2 1 #f)` exposes both a stale value and different
identities before the region even exits.

On `aae4153d7` the VM passed all 22 observations. JIT and AOT each
failed 17. The VM can retain an entire region when a continuation escapes.
Passing these checks says nothing about when memory is reclaimed.
The fixture covers single-threaded vector and pair stores. It leaves
cross-thread publication, cycles, allocation failure and other store
channels open.
