---
kind: guide
status: current
owner-area: docs
since: v1.4.1-connection
sources:
  - site/static/course-kit/course-manifest.json
  - site/static/course-kit/vm-worker.js
  - site/static/course-kit/permalink.js
  - site/static/course-kit/course-harness.esk
  - site/static/course-kit/verify_course.py
---

# Interactive Courses & Shared Course Backbone

Eshkol ships a unified, 100% dogfooded interactive course and verification backbone hosted directly on **`eshkol.ai/course-kit/`**. Every course site compiles its reader, labs, and exercises from Pure Eshkol to WebAssembly and runs against the same pinned Eshkol VM and cross-platform native compiler.

## Live Courses & Real Shipped Software

| Project | Role | Status | Link |
|---|---|---|---|
| **The Little Eshkoler** | Beginner Socratic warm-up (17 chapters, 64 runnable WASM cards with `#code=` Playground links) | Live | [little.eshkol.ai](https://little.eshkol.ai/) |
| **SICP in Eshkol** | Complete 1,018-page interactive edition + 15 new sections (`514/514` auto-graded exercises, 16 studios, live SVG autodiff) | Live | [sicp.eshkol.ai](https://sicp.eshkol.ai/) |
| **Why Eshkol? (Live Proof)** | Executable side-by-side comparison vs. Python, PyTorch, and classic Scheme | Live | [sicp.eshkol.ai/compare.html](https://sicp.eshkol.ai/compare.html) |
| **Eshkol Fieldbook** | Offline-first scientific measurement diffing & NIST calibration tool (browser WASM + native macOS/Linux/Windows binaries) | Live | [tsotchke/eshkol-fieldbook](https://github.com/tsotchke/eshkol-fieldbook) |
| **PAIP in Eshkol** | Peter Norvig's *PAIP* adapted to Eshkol (Chapters 1–9 verified, 1,579 checks, SBCL cross-engine parity) | In progress | — |
| **Upcoming Canon** | 3 additional *Little Eshkol* books, *The Little Typer*, and *SINSCP* | Planned | — |

## Shared Backbone Assets (`https://eshkol.ai/course-kit/`)

Every new course site reuses these canonical artifacts instead of reinventing grading, permalinks, or CI:

- [`course-manifest.json`](/course-kit/course-manifest.json) — machine-readable registry of all courses, shipped apps, and shared runtime/auth endpoints.
- [`vm-worker.js`](/course-kit/vm-worker.js) — battle-tested Web Worker auto-grader (`514/514` WASM verified, `576/576` anti-spoof verified, lazy static `afterSrc` loading, empty-starter guard, bare-literal spoof rejection, and `elapsed_ms` timing).
- [`permalink.js`](/course-kit/permalink.js) — safe `#code=<base64url>` shareable snippet encoder/decoder (hydrates an editor without ever auto-executing untrusted URL code).
- [`course-harness.esk`](/course-kit/course-harness.esk) — pure-Eshkol test harness (`check-equal`, `check-near`, `check-true`, `check-summary!`) for native CLI and AOT verification with zero external dependencies.
- [`verify_course.py`](/course-kit/verify_course.py) — parameterized Playwright WASM CI gate that verifies reference solutions, real-student stripped-assertion solutions, and bare-literal anti-spoof rejection against any course's `data/runs/*.json` directory.

## Verify Any Course Locally

```sh
python3 site/static/course-kit/verify_course.py \
  --site-dir /path/to/course/site \
  --runs-dir /path/to/course/site/data/runs
```
