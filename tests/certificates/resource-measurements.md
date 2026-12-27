---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - tests/certificates/run_map_invariance_stress.py
  - tools/certcheck/eshkol_certcheck.py
---
# Interpreting certificate stress measurements

Run from the repository root with Python 3.

```sh
python3 tests/certificates/run_map_invariance_stress.py --memory-limit-mib 512
```

The driver measures peak resident memory in an uncapped run and repeats
the check under an address-space limit. Read the verdict and memory
figure from the same run. A 512 MiB cap in the second run is compatible
with an uncapped resident set of 611 MiB in the first.

## What each control covers

| Control | Bounds | Does not bound |
|---|---|---|
| Work units and term products, per claim and per document | The polynomial arithmetic the checker performs, counted deterministically | Processor time, parsing, identifier and hash verification |
| Residence estimates, per claim and for the dependency record | The polynomials the checker holds while checking one claim, and the propositions it keeps for later claims of the document | The parsed document, the interpreter, allocator overhead |
| Document byte and claim-count limits | The size of what is read | The memory needed to hold it once parsed |
| Address-space cap (`--memory-limit-mib`) | The memory of the whole process, enforced by the operating system | Nothing within the process is exempt |

## Parsed-document memory

A document is read and parsed whole before any claim is checked. In the
measured cases the resident set of the process is about ten times the
encoded size of the document:

| Document | Encoded size | Largest record residence estimate | Resident set, no cap |
|---|---|---|---|
| 32 premises of 4096 terms | 9.0 MB | 29.3 MiB | 147 MiB |
| 200 premises of 4096 terms | 55.3 MB | 63.2 MiB | 611 MiB |
| 232 premises of 4096 terms | 63.9 MB | 63.2 MiB | 688 MiB |

A document within the 64 MiB byte limit can therefore need about 690 MiB.
No internal estimate accounts for this, and none is intended to.

These measurements are examples from the stress campaign. The ratio depends
on document shape, interpreter and allocator. Work units measure arithmetic
charges. Observed time per unit ranged from about 80 to 2,000 ns across the
cases. Use a process limit for containment. A check that stops at that
limit is inconclusive (exit 3). The cap does not guarantee completion.

See the [checker reference](../../docs/reference/stdlib/certificate.md#reporting-checker-work)
for the output fields.
