# Contributing to Eshkol

Thank you for your interest in contributing to Eshkol! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Contributing to Eshkol](#contributing-to-eshkol)
  - [Table of Contents](#table-of-contents)
  - [Code of Conduct](#code-of-conduct)
  - [Getting Started](#getting-started)
    - [Development Environment Setup](#development-environment-setup)
    - [Building the Project](#building-the-project)
    - [Running Tests](#running-tests)
  - [How to Contribute](#how-to-contribute)
    - [Reporting Issues](#reporting-issues)
    - [Suggesting Enhancements](#suggesting-enhancements)
    - [Pull Requests](#pull-requests)
    - [Branch Protection and Required Checks](#branch-protection-and-required-checks)
  - [Development Guidelines](#development-guidelines)
    - [Coding Standards](#coding-standards)
      - [C Code](#c-code)
      - [TypeScript Code (MCP Tools)](#typescript-code-mcp-tools)
    - [Documentation](#documentation)
    - [Testing](#testing)
  - [Project Structure](#project-structure)
  - [Communication](#communication)
  - [Priority Areas for Contribution (v1.4+)](#priority-areas-for-contribution-v14)
    - [Immediate Priorities (v1.4.1-ABI & v1.4.5-accelerate)](#immediate-priorities-v141-abi--v145-accelerate)
    - [Near-Term (v1.5.0-intelligence)](#near-term-v150-intelligence)
    - [Ongoing](#ongoing)
  - [Recognition](#recognition)

## Code of Conduct

We expect all contributors to adhere to our Code of Conduct. Please be respectful and considerate of others when participating in our community.

## Getting Started

### Development Environment Setup

To set up your development environment for Eshkol, you'll need:

1. **C/C++ Compiler**
   - A C17 + C++20 compiler — the standards `CMakeLists.txt` enforces
     (`CMAKE_C_STANDARD 17`, `CMAKE_CXX_STANDARD 20`)
   - GCC 11+ or Clang 14+ — the toolchain the CI matrix actually builds with
     (the `ubuntu-22.04` / `ubuntu-22.04-arm` runners' defaults). Older
     compilers are untested and not supported
   - On macOS: the default AppleClang (macOS 14 / macOS 15 runners)
   - On Linux: `sudo apt install build-essential`
   - On Windows: Visual Studio 2022 with Desktop development for C++ and
     LLVM 21 ClangCL

2. **CMake**
   - Version 3.14 or higher
   - On macOS: `brew install cmake`
   - On Linux: `sudo apt install cmake`
   - On Windows: Download from [cmake.org](https://cmake.org/download/)

3. **LLVM**
   - Version 21 required for lite/native builds
   - On macOS: `brew install llvm@21`
   - On Linux: install `llvm-21` and `llvm-21-dev` from `apt.llvm.org`
   - On Windows: install the official LLVM 21 SDK and point `LLVM_DIR` at its `lib/cmake/llvm` directory
   - Ensure `llvm-config` is in your PATH on macOS/Linux, or set `LLVM_DIR` on native Windows

4. **Image I/O codecs**
   - Nothing to install: PNG, JPEG, BMP and WebP codecs are part of the runtime on every platform

5. **Git**
   - On macOS: `brew install git`
   - On Linux: `sudo apt install git`
   - On Windows: Download from [git-scm.com](https://git-scm.com/download/win)

### Building the Project

1. Clone the repository:
   ```bash
   git clone https://github.com/tsotchke/eshkol.git
   cd eshkol
   ```

2. Create a build directory and build the project:
   ```bash
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel
   ```

### Running Tests

Run the full test suite:

```bash
# From the project root
bash scripts/run_all_tests.sh
```

Or run specific test categories:

```bash
# Individual test suites
bash scripts/run_bignum_tests.sh
bash scripts/run_rational_tests.sh
bash scripts/run_parallel_tests.sh
bash scripts/run_gpu_tests.sh
bash scripts/run_signal_tests.sh
bash scripts/run_macros_tests.sh
# ... see scripts/ directory for all test runners
```

### Testing the Bytecode VM

The bytecode VM can be built and tested independently:

```bash
# Build through the canonical target so every runtime dependency is linked.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target eshkol-vm-standalone-test --parallel

# Run all 50 built-in tests
ESHKOL_VM_NO_DISASM=1 ./build/eshkol-vm-standalone-test

# Run a single Eshkol program through the VM
./build/eshkol-vm-standalone-test program.esk
```

### Building the Website

The website is written in Eshkol and compiled to WebAssembly. Its published
documentation pages come from one manifest, `site/pages.json`, which names each
Markdown source, its slug and its navigation section. To publish a page, add a
manifest entry and run `scripts/build-site-content.sh`; the generated sidebars
pick it up with no change to `site/src/main.esk`. Before opening a pull request,
run `python3 scripts/build_site_content.py --check` (manifest, fragments and
navigation agree), `python3 scripts/verify_site_release.py` (release facts match
`tests/coverage/release_record.json`) and `python3 scripts/site_smoke.py`
(the pages render in a real browser with no console errors); the Pages deploy
runs the same three.


```bash
# Compile the website
./build/eshkol-run --wasm site/src/main.esk -o site/static/eshkol-site.wasm

# Rebuild the browser REPL VM (site/static/eshkol-vm.{js,wasm})
# CI pins emsdk 4.0.22 (.github/workflows/ci.yml); use the same version locally
# or the bundle can diverge from the checked-in artifact.
. "$EMSDK/emsdk_env.sh"
scripts/build-wasm-repl.sh

# Serve locally
cd site/static && python3 -m http.server 8888
```

The REPL VM bundle is a **checked-in artifact** and neither `scripts/build-site.sh`
nor the Pages deploy regenerates it, so it must be rebuilt whenever
`lib/backend/vm_wasm_repl.c`, `lib/backend/eshkol_vm.c`, one of the `lib/core`
translation units it links, or the prelude cache changes — otherwise the
browser REPL silently keeps running an older VM.

`scripts/build-wasm-repl.sh` is the canonical recipe and the only place it is
written down. It used to be a copied-out `emcc` line here, and a copied-out
list of sources is a list that drifts: because the link needs
`ERROR_ON_UNDEFINED_SYMBOLS=0` (a few leaf runtime deps genuinely have no WASM
implementation), a translation unit missing from the list does not fail the
build — emscripten substitutes an ABORTING STUB and the omission only shows up
when a visitor's expression reaches it and kills the whole module. That is how
the list came to lag `lib/core/tensor_validation.cpp` and ship a bundle in
which `(make-tensor (list 2 2) 1.0)` aborted the REPL. The script now shares
its source list with the CI execute-and-diff lane
(`scripts/lib/wasm_vm_sources.sh`), so the bundle users load and the module CI
executes are the same link, and it FAILS on any undefined symbol outside the
documented allowlist (`eshkol_qrng_uint64`, `eshkol_qrng_double`,
`eshkol_linear_solve`, `eshkol_capability_require` — kept as aborting stubs on
purpose, so a program calling them fails cleanly rather than mis-executing).

The script needs a CONFIGURED CMake build dir for `eshkol/build_config.h`;
configuring is enough, nothing native is linked.

After rebuilding, check the bundle in node before committing it — the same
`repl_eval` entry point the site uses. Note that Emscripten delivers stdout to
the embedder one COMPLETE LINE at a time, so this smoke test ends with an
expression whose auto-printed answer terminates the line:

```bash
node -e '
const f=require("./site/static/eshkol-vm.js");
f({print:t=>console.log(t)}).then(m=>{
  const ev=m.cwrap("repl_eval","string",["string"]);
  ev("(sqrt 2.0)");                                             // 1.4142135623730951
  ev("(define (v p) (+ (* (vref p 0) (vref p 0)) (* (vref p 1) (vref p 1))))");
  ev("(gradient v (vector 3.0 4.0))");                          // #(6 8)
  ev("(tensor-shape (make-tensor (list 2 2) 1.0))");            // (2 2)
});'
```

The CI lane `wasm-execute-diff` gates this surface too: see
`tests/wasm_diff/REPL_TRANSCRIPT.tsv`, which pins the transcript a
line-oriented host receives from `repl_eval`.

Then update the VM WASM size statistic in `site/src/main.esk` (the `s2`
`"...KB"` cell) to match the new artifact — `scripts/verify_site_release.py`
fails if the published number drifts by more than 1KB.

## How to Contribute

### Reporting Issues

If you find a bug or have a suggestion for improvement:

1. Check the [GitHub Issues](https://github.com/tsotchke/eshkol/issues) to see if the issue has already been reported.
2. If not, create a new issue with a clear title and description.
3. Include steps to reproduce the issue, expected behavior, and actual behavior.
4. If possible, include code examples, logs, or screenshots.

### Suggesting Enhancements

We welcome suggestions for new features or improvements:

1. Check the [ROADMAP.md](ROADMAP.md) to see if your suggestion is already planned.
2. Check existing issues to avoid duplicates.
3. Create a new issue with the label "enhancement".
4. Clearly describe the feature and its benefits.
5. If possible, outline how the feature might be implemented.

### Pull Requests

We follow a standard GitHub flow for contributions:

1. Fork the repository.
2. Create a new branch for your feature or bugfix: `git checkout -b feature/your-feature-name` or `git checkout -b fix/issue-description`.
3. Make your changes, following our [coding standards](#coding-standards).
4. Add or update tests as necessary.
5. Update documentation to reflect your changes.
6. Commit your changes with clear, descriptive commit messages.
7. Push your branch to your fork: `git push origin your-branch-name`.
8. Submit a pull request to the `master` branch of the Eshkol repository.
9. Respond to any feedback or questions during the review process.

### Branch Protection and Required Checks

`master` is branch-protected. The protection rules themselves are applied in the
repository settings (Settings → Branches → branch protection rule for `master`);
this section is the authoritative reference for *what* that configuration
requires, checked directly against
`gh api repos/tsotchke/eshkol/branches/master/protection` on 2026-08-26. It is
the enforcement half of the closed-loop assurance architecture
(`docs/design/adr/0010-closed-loop-assurance.md`, closing AR1 gap A5): before this
was in place, `master` had zero required checks and every lane was advisory.

**Required status checks** (16 contexts; a PR cannot merge until all of these are
green):

- `guard` — enforces the commit-identity allowlist on every PR (workflow
  `identity-guard.yml`, job id `guard`).
- `assurance-gates`, `surface-manifest`, `wasm-execute-diff`.
- `linux-x64-asan-ubsan` — the memory-safety (ASan + UBSan) lane; required so
  address/UB regressions cannot merge behind an advisory lane.
- `linux-x64-xla`, `linux-arm64-xla`, `windows-arm64-xla`, `macos-arm64-xla`,
  `macos-x64-xla`.
- `linux-x64-cuda`, `linux-arm64-cuda`, `windows-x64-cuda`.
- `windows-arm64-lite`, `macos-arm64-lite`, `macos-x64-lite`.

**Other rule-set settings**, matching the live config exactly rather than an
aspirational description of it:

- `strict: false` — a branch does **not** have to be up to date with `master`
  before merging.
- `enforce_admins: true` — the rules apply to repository administrators too;
  there is no bypass.
- `required_linear_history: true`.
- No pull-request review count is required (there is no
  `required_pull_request_reviews` block on the rule), so there is nothing to
  "dismiss" on new commits — that behavior does not exist on this repository.
- Force pushes and branch deletion are both disabled on `master`.
- The repository is squash-only: `allow_squash_merge: true`,
  `allow_merge_commit: false`, `allow_rebase_merge: false`. Every PR lands on
  `master` as a single squash commit.

**Advisory checks** (run on every PR and must be *reviewed* before merge, but do
not mechanically block it):

- `linux-x64-lite`, `linux-arm64-lite` — demoted out of the required set; both
  lite lanes hit chronic hosted-runner reclaim (exit 143 / `BlobNotFound`)
  independent of code changes, so they cannot gate the default merge.
- `quantum-macos` — opt-in Moonlab quantum lane (`continue-on-error`, networked).
- `mesh-gate-advisory` — self-hosted mesh CI lane (see
  `docs/platform/SELF_HOSTED_RUNNERS.md`); skips rather than blocks when no
  self-hosted runner is online.
- `bench-smoke`.

Note that the XLA and CUDA lanes are **required**, not advisory, on this
repository — an earlier draft of this section described them as optional; the
live rule set does not.

Advisory does not mean ignorable: a reviewer checks **all** lanes, including the
advisory ones, before merging, and dedupes stale check entries by taking the latest
run per lane name. Re-run the failed jobs once before treating a lite-lane red as a
real regression.

**What `assurance-gates` actually checks.** This is the one required context
that runs on every PR shape, docs-only included, because it builds nothing —
it is pure Python over the checked-out files. Every gate below runs its own
`--self-test` first (deliberately broken fixtures it must go red on), so the
job proves each gate CAN fail before it reports that nothing failed. Run any
of them locally before pushing:

```bash
python3 scripts/check_ledger_integrity.py    # .icc/silent-wrong-ledger.yaml: no duplicate ids, every entry well-formed
python3 scripts/check_oracle_schema.py       # .icc/completion-oracles.yaml parses; every criterion is gradeable
python3 scripts/gate_no_silent_wrong.py      # no open, unwaived SILENT-WRONG flaw ships
python3 scripts/audit_oracle_false_green.py  # no oracle target reads ready on zero evidence
python3 scripts/gate_ad_shared_node_model.py # every AD op routes through a declared, exact carrier
python3 scripts/gate_exhaustive_dispatch.py  # no dispatch switch over a closed enum carries a `default:`
python3 scripts/check_required_context_consistency.py --offline
python3 scripts/check_surface_counts.py      # quoted language-surface counts have not drifted
python3 scripts/check_ps1_encoding.py        # tracked *.ps1 are ASCII, or BOM-marked UTF-8
python3 scripts/check_self_verdicts.py       # no self-reported failure hides behind a PASS verdict
python3 scripts/check_build_fingerprint.py   # no harness's recorded binary fingerprint is stale
python3 scripts/check_evidence_staleness.py --require-trace-dir
```

Three of these reject changes that look harmless:

- **Exhaustive dispatch.** A `switch` over a closed enum may not carry a
  `default:` clause. Adding an enumerator means updating every registered
  dispatch site; a `default:` that silently absorbs the new member is the
  defect this gate exists to stop. The compiler enforces it too
  (`-Werror=switch -Werror=switch-enum`, or the
  `ESHKOL_EXHAUSTIVE_SWITCH_BEGIN` macros in
  `inc/eshkol/exhaustive_dispatch.h`), but a failed build produces an absence
  rather than evidence, so the gate re-derives each enum's members from its
  own definition and reports.
- **PowerShell encoding.** A tracked `*.ps1` or `*.psm1` may not contain a
  non-ASCII byte without a UTF-8 BOM. PowerShell 5.1 decodes a BOM-less script
  in the system ANSI code page; pwsh 7 assumes UTF-8. A file that parses
  cleanly under pwsh 7 can throw a cascade of parse errors on a Windows 5.1
  host, so an em dash in a comment is a real breakage.
- **Surface counts.** If you change the language surface, the counts quoted in
  `README.md`, `docs/FEATURE_MATRIX.md`, `docs/TEST_COVERAGE.md`,
  `.icc/architecture-model.yaml` and every `docs/reference/*/INDEX.md` must
  move with it. `scripts/check_surface_counts.py` is the drift checker.
- **Release facts.** The release date, the release status and the CTest and
  VM-parity totals live in `tests/coverage/release_record.json` and nowhere
  else. Change the record, run `python3 scripts/check_surface_counts.py --sync`
  and `scripts/build-site-content.sh`, and the same gate confirms that every
  release-facing document and generated site page agrees.

Two further gates run with ICC rather than in this job:
`scripts/check_doc_claims_residual.py` requires every ICC `doc-typed-claims`
"wrong" finding to be either allowlisted in `.icc/doc-claims-allowlist.yaml`
or an open, tracked DOC-DEBT ledger item, and
`scripts/check_evidence_staleness.py` refuses to grade an empty trace
directory as a pass.

**Release-blocking readiness.** Publishing a release is additionally gated by the
`release-readiness-gate` job in `.github/workflows/release.yml`, which regenerates
the oracle traces at the tagged SHA and runs `icc architecture-verify` + trace-aware
`icc readiness` for the tag being released (`RELEASE_TARGET`, e.g. `v1.3.6-evolve`,
through `scripts/run_v1_3_readiness.sh`). `publish-release` depends on it, so **no
release asset is published unless readiness is ready/100** at the cut SHA. The gate
requires ICC to be provisioned on the release runner via the `ICC_BIN` repository
variable (a path to the ICC binary; optionally `ICC_REPO` for the registered index
name, default `eshkol_lang`). If ICC is unavailable on a real tag push the gate
emits a loud error and blocks the release — it never fail-opens to a green publish.
A non-publishing `workflow_dispatch` dry run requires the same evidence when
`strict_readiness=true`; the default dry run reports readiness as advisory.

The runner also needs SBCL and `prlimit` for the pinned Rosette Wire oracle,
and Python development headers matching its interpreter. The workflow creates
an isolated environment containing pybind11, NumPy, and PyYAML and enables the
Python binding lifetime test. Provision native prerequisites before dispatch;
the workflow does not install system packages on the shared runner.

The readiness recipe runs baseline coverage and VM parity, smoke probes,
remaining evidence producers and architecture verification, then the final ICC
verdict in separate steps. Each step uses the same compiler/runtime artifacts
and evidence cohort, bound to the commit and workflow run attempt. A failed or
missing earlier phase cannot be resumed as a completed phase.

## Development Guidelines

### Coding Standards

We follow these coding standards for consistency:

#### C Code

- Use 4 spaces for indentation (no tabs).
- Follow the [Linux kernel coding style](https://www.kernel.org/doc/html/latest/process/coding-style.html) with some modifications:
  - Use camelCase for function names and variables.
  - Use PascalCase for struct and enum names.
  - Use ALL_CAPS for macros and constants.
- Prefix all public functions with `eshkol_`.
- Keep lines under 100 characters when possible.
- Add comments for complex logic or non-obvious behavior.
- Use descriptive variable and function names.

#### TypeScript Code (MCP Tools)

- Use 2 spaces for indentation.
- Follow the [TypeScript Style Guide](https://google.github.io/styleguide/tsguide.html).
- Use camelCase for variables and functions.
- Use PascalCase for classes, interfaces, and type aliases.
- Use descriptive names and add JSDoc comments.

### Documentation

Good documentation is crucial for the project:

- Update relevant documentation when making changes.
- Document all public APIs with clear descriptions, parameters, and return values.
- Add examples for complex features.
- Keep the README and other high-level documentation up to date.
- Use Markdown for all documentation files.

The documentation system (page kinds, front matter, evergreen wording, facts
rendered from sources, executed examples and every documentation gate) is
described in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md). In short:

- **A change updates its pages in the same pull request.** A behaviour change
  updates the reference, guide or tutorial that describes it; a new capability
  adds its reference entry, a runnable example and a changelog line.
- **Every pull request has a changelog home.** Reference it as `(#N)` in the
  release section of `CHANGELOG.md`, or, if no user can observe it, add a
  reasoned entry to `tests/coverage/changelog_no_user_facing_change.json`.
  `python3 scripts/check_changelog_completeness.py --pending-pr <N>` checks it.
- **New and substantially edited pages carry front matter**, and evergreen pages
  carry no release narrative; `python3 scripts/check_doc_front_matter.py`
  checks both.
- **Release facts come from `tests/coverage/release_record.json`.** Edit the
  record and run `python3 scripts/check_surface_counts.py --sync`; never retype
  a date, total or status.
- **Generated artifacts are regenerated, never hand-edited**, and each has a
  freshness check: `docs/api/` (`scripts/gen_api_docs.py --check`), the
  language surface (`scripts/gen_language_surface.py --check`), the ledger
  aggregate (`scripts/gen_silent_wrong_ledger.py --check`), the browser import
  glue (`scripts/generate_wasm_import_glue.py --check`) and the site pages
  (`scripts/build-site-content.sh`).

#### Scripts, evidence paths and generated files

A script that reads `TRACE_DIR` or `ICC_TRACE_DIR` makes it absolute with the
helpers in `scripts/lib/evidence_paths.sh` before first use; a relative value
means relative to the repository root. A script that writes a generated file at
a path held in a variable uses `scripts/lib/checked_write.sh`
(`eshkol_install_tmp` then `eshkol_install_checked`, `eshkol_checked_rm`,
`eshkol_resolve_trusted_command`), so a reader never sees a partial file.

#### Auditing a change with ICC

The repository's code-index and audit tool (ICC) is how a change is checked
against the rest of the tree. Register the checkout once
(`icc init --repo <alias> --path <checkout>`), reindex after committing
(`icc reindex --repo <alias> --full`), then before opening a pull request run
`icc impact-analysis --repo <alias> --since <base>` to see what the change
reaches, `icc pre-commit-check --repo <alias> --architecture-model
.icc/architecture-model.yaml` for the architecture invariants, and, for a
documentation change, `icc doc-typed-claims` with
`python3 scripts/check_doc_claims_residual.py` so no new wrong claim lands.
A new Architecture Decision Record takes the next free number and is registered
with `icc adr import-markdown --repo <alias> --dir docs/design/adr`.

#### API Reference (docs/api/)

`docs/api/` is a generated browsable reference for the public C/C++ headers
under `inc/eshkol/**/*.h`, harvested from their Doxygen `/** @brief ... */`
comment blocks by `scripts/gen_api_docs.py`. It is not hand-edited.

When you add or change a Doxygen comment on a public header symbol, verify the
generator locally, but do not add regenerated `docs/api/` changes to the pull
request. The post-merge workflow updates the committed reference on `master`:

```sh
make api-docs          # optional local preview
make api-docs-check    # verify generator health against the checked-in pages
```

The generator is documentation-only — it never modifies files under `inc/`
— and its output is deterministic (sorted, stable across re-runs), so a
regeneration with no underlying comment changes produces an empty diff. It
CI runs `make api-docs-check` for every pull request. After merge,
`.github/workflows/regenerate-api-docs.yml` regenerates and commits `docs/api/`
only when there is a diff, with concurrency protection and no attribution
trailers. Do not use a `.gitattributes` merge driver for this directory.

#### Examples in the tutorials and gated guides are executed

Every fenced `scheme` block in a gated documentation scope (`docs/tutorials/`,
the gradual-typing guide and the upgrade page; the list is `GATED_SCOPES` in
`scripts/doc_audit/extract_examples.py`) is run by
`scripts/doc_audit/check_doc_examples.py` on the JIT (`eshkol-run -r`, what
the REPL runs) and as an AOT binary, in CI and in the release evidence run.
Run it before you push a tutorial change:

```sh
python3 scripts/doc_audit/check_doc_examples.py --eshkol-run build/eshkol-run \
    --only docs/tutorials/12_LISTS.md
```

An example must exit 0 within its time limit without writing an error
diagnostic, and what it prints must be what the page says:

- `(take '(a b c) 2)  ;; => (a b)` on the same line, or `;; => (a b)` on the
  line under the form, is compared with the value the build shows. The
  annotation names a value, so `12.0` matches a printed `12`, `"abc"` matches
  `abc`, text after the value is commentary, `0.7616...` matches a number that
  shortens to those digits, and `~2.0` means approximately.
- A block that starts with `> ` is a REPL transcript: the lines under each
  input are its expected output.
- A bare or `text` fence directly under an example is its exact stdout.

A block is tried on its own and then after the page's earlier examples, so a
later example may use an earlier definition. When an example cannot be checked,
say so on the line above its fence; the rendered page does not change:

```markdown
<!-- doc-example: skip platform-specific: needs the browser DOM -->
<!-- doc-example: run-only nondeterministic: prints the current time -->
<!-- doc-example: known-defect SW-179: the documented result, and what the build does instead -->
<!-- doc-example: file mylib.esk: the module the next example requires -->
<!-- doc-example: output stdout: what the program above prints -->
```

`skip` and `run-only` take one of `pseudo-code`, `fragment`,
`platform-specific`, `nondeterministic`, `interactive` or `external-resource`.
`known-defect` names an open ledger entry: use it when the page states the
designed behaviour and the implementation is wrong, instead of editing the page
down to match the bug. The example is still run, and the gate fails the day it
passes so the marker cannot outlive the defect. The number of marked examples
per file is ratcheted in `scripts/doc_audit/example_gate_baseline.json`; after
removing a marker, lower it with `--update-baseline`. The conventions are
specified in the headers of `scripts/doc_audit/extract_examples.py` and
`scripts/doc_audit/check_expected.py`.

### Silent-wrong ledger entries

The aggregate `.icc/silent-wrong-ledger.yaml` is generated. Add a new ledger
entry as `.icc/ledger/entries/SW-NNN.yaml` and place any top-level metadata in
`.icc/ledger/meta.yaml`; do not hand-edit the aggregate. Run
`python3 scripts/gen_silent_wrong_ledger.py` and verify it with
`python3 scripts/gen_silent_wrong_ledger.py --check`. The generator rejects
duplicate IDs across files, and CI rejects a stale aggregate.

### Testing

We strive for good test coverage:

- Add tests for new features.
- Update tests when modifying existing features.
- Ensure all tests pass before submitting a pull request.
- Follow the existing test patterns in the codebase.

Every root-cause fix ships with a dedicated regression gate wired into the
readiness oracle, not merely a test file. A gate that cannot fail is not a
gate: if you add one, add a self-test or a deliberate-failure fixture that
proves it goes red. See [docs/TESTING.md](docs/TESTING.md) for the full
harness inventory and
[docs/design/PILLAR_CI_INVENTORY.md](docs/design/PILLAR_CI_INVENTORY.md) for
what runs per-PR versus nightly.

## Project Structure

Understanding the project structure will help you contribute effectively:

```
eshkol/
├── build/                  # Build output (generated)
├── docs/                   # Documentation
│   ├── architecture/       # Architecture overview
│   ├── breakdown/          # Deep-dive technical docs (20 files)
│   ├── components/         # Component documentation
│   ├── development/        # Development workflow
│   └── vision/             # Vision and design history
├── exe/                    # Compiler and REPL executables
│   ├── eshkol-run.cpp      # AOT compiler
│   └── eshkol-repl.cpp     # JIT REPL
├── inc/eshkol/             # Public header files
│   ├── backend/            # Code generation headers (21 modules)
│   ├── core/               # Runtime headers (logic, inference, workspace)
│   ├── frontend/           # Parser, macro expander headers
│   └── types/              # Type system headers
├── lib/                    # Implementation source code
│   ├── backend/            # LLVM codegen (21 modules)
│   │   ├── gpu/            # GPU backends (Metal, CUDA)
│   │   └── xla/            # XLA/StableHLO backend
│   ├── core/               # Runtime (arena, AST, logic, inference, workspace)
│   ├── frontend/           # Parser, macro expander
│   ├── math/               # Math stdlib (special functions, ODE, constants)
│   ├── signal/             # Signal processing (FFT, filters)
│   ├── ml/                 # Machine learning stdlib
│   ├── random/             # Random number generators
│   ├── web/                # Web/WASM platform
│   ├── repl/               # JIT compiler
│   └── types/              # Type checker, HoTT types
├── tests/                  # Test suite (46 suites by feature)
│   ├── autodiff/           # AD tests (3 modes)
│   ├── bignum/             # Arbitrary-precision integer tests
│   ├── complex/            # Complex number tests
│   ├── features/           # Core language features
│   ├── logic/              # Consciousness engine tests
│   ├── numeric/            # Numeric regression tests
│   ├── parallel/           # Parallel primitives tests
│   ├── signal/             # Signal processing tests
│   └── ...                 # 26 more test directories
├── tools/                  # Developer tools
│   ├── lsp/                # Language Server Protocol
│   ├── pkg/                # Package manager (eshkol-pkg)
│   └── vscode-eshkol/      # VSCode extension
├── scripts/                # Build and test scripts
├── CMakeLists.txt          # Main build configuration
├── CONTRIBUTING.md         # This file
├── LICENSE                 # MIT license
├── README.md               # Project overview
└── ROADMAP.md              # Development roadmap
```

## Communication

- **GitHub Issues**: For bug reports, feature requests, and specific technical discussions.
- **GitHub Discussions**: For general questions, ideas, and community discussions.
- **Pull Requests**: For code contributions and code reviews.

## Priority Areas for Contribution (v1.4+)

v1.0-foundation, v1.1-accelerate, v1.2-scale, and v1.3.0-evolve (arbitrary-order
AD, full R7RS conformance, closure/TCO/memory hardening) are **complete**, and
v1.3.1 through v1.3.4-evolve have landed further robustness for long-running,
resident programs, an opt-in differentiable quantum stack, and a
consumer-hardening correctness wave (automatic per-iteration reclamation,
race-free `parallel-map`, exact gradients through every callable form, R7RS
exactness contagion on both engines). We welcome contributions for upcoming
releases. v1.3.5-evolve integrates compiler/VM, AD, tensor and checkpoint
correctness work, and v1.3.6-evolve documents the 46 mathematics examples and
binds publication to complete source-bound measurements; each release battery
is recorded in `RELEASE_NOTES.md`.

### Immediate Priorities (v1.4.1-ABI & v1.4.5-accelerate)
1. **Embedding SDK & ABI Stage (`v1.4.1-ABI`)**: Packaged `libeshkol_repl_lib` / C ABI SDK archives and release manifests
2. **Accelerator & Distributed Execution (`v1.4.5-accelerate`)**: PJRT GPU/TPU execution and multi-node collectives
3. **Debugger**: REPL step-through with breakpoints + variable inspection

Shipped in `v1.4.0-connection`: linear TCP/UDP/Unix sockets, OpenSSL TLS, O(1) event-loop HTTP/WebSocket/SSE, compile-time linear resource tracking (`--strict-resources`), WAL persistence, subprocess sandboxing, WebGPU browser VM dispatch, exact-rational tensors, arbitrary-depth nested AD, the Full Mathematics Programme, and 100% zero-waiver VM parity (`1,007/1,007`).

### Near-Term (v1.5.0-intelligence)

v1.5.0 publishes after v1.4.5-accelerate; its earlier 2026-12-05 target is under
joint rebaseline (see [ROADMAP.md](ROADMAP.md)).

1. **Neural-Symbolic Search**: Differentiable logic programs (building on v1.1 consciousness engine)
2. **Symbol Embeddings & Soft Unification**: Differentiable similarity over the knowledge base
3. **LSTM/GRU Cells**: Standard recurrent neural architectures
4. **Multi-GPU Support**: Distribute work across multiple GPUs

### Ongoing
1. **Documentation**: Tutorials, examples, case studies
2. **Testing**: Expanded test coverage, benchmarking
3. **Standard Library**: Additional modules and utilities
4. **Bug Fixes**: Report and fix any issues found

See [ROADMAP.md](ROADMAP.md) for complete development plans.

## Recognition

We value all contributions and will recognize contributors in our release notes and on the project website. Significant contributors may be invited to join the core team.

Thank you for contributing to Eshkol!
