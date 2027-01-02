#!/usr/bin/env python3
"""Release & CI gate: verify structural and source-bound documentation truth invariants.

Motivating incident (2027-01-02 full 119-doc Fable supervision audit):
Alongside surface/builtin count drift closed by `scripts/check_surface_counts.py`,
the audit uncovered structural and source-bound documentation drift classes that
had silently accumulated across active docs because no automated gate checked them
against live source files:

1. Duplicate pasted prose paragraphs within a section
   (e.g. `docs/COMPLETE_LANGUAGE_SPECIFICATION.md` SW-152 double-paste).
2. Malformed quadruple-asterisk Markdown emphasis (`****token****`,
   e.g. `docs/NOESIS_TRAJECTORY.md`).
3. Live LLVM `*codegen*.cpp` module & line count drift in `docs/DESIGN.md`
   (39 modules / 118,470 lines cited vs 61 `lib/backend/**/*codegen*.cpp` files / 114,699 lines).
4. Stale GitHub Actions version recommendations in `docs/breakdown/CI_CD.md`
   (`actions/upload-artifact@v4` vs live `.github/workflows/ci.yml` & `release.yml` `@v7`).
5. LSP `get_doc()` hover entry count, enumerated-list self-consistency, and §6
   source-file line-range / symbol citations in `docs/breakdown/DEVELOPER_TOOLS.md`
   (cited 16 entries while listing 23 and pointing at drifted line numbers).
6. Contradictory CLI behaviour claims in `docs/breakdown/PACKAGE_MANAGER.md`
   (`eshkol-pkg remove` telling users `eshkol-pkg clean` reclaims cache when
   `tools/pkg/eshkol_pkg.cpp::cmd_clean` only deletes `build/`).
7. Core C struct drift (`eshkol_knowledge_base_t` in `docs/breakdown/TYPE_SYSTEM.md`
   omitting `pred_index` from `inc/eshkol/core/logic.h` and claiming "v1.2 will add
   predicate indexing").
8. Weight-matrix arena bump-pointer drift in
   `docs/breakdown/VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md` (claiming `+5` for bounded
   list construction when `lib/backend/weight_matrices.c::OP_PACK_REST` advances
   `S_ARENA_NEXT` by `MEM_SIZE - n_fixed`).
9. Broken relative Markdown links across active documentation.

Design invariants:
- Every check derives ground truth live from the repository's source files rather
  than relying on a static stale-value blocklist.
- Fail-closed anchors: when a target file exists on disk, a missing source or doc
  anchor emits an explicit `anchor_missing` finding rather than silently returning
  zero findings.

Usage:
    python3 scripts/check_doc_truth_invariants.py
    python3 scripts/check_doc_truth_invariants.py --no-trace
    python3 scripts/check_doc_truth_invariants.py --format json
    python3 scripts/check_doc_truth_invariants.py --self-test

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE_DIR = REPO_ROOT / "scripts" / "icc_traces"
TRACE_BASENAME = "doc_truth_invariants_gate.jsonl"
PROBE_ID = "doc_truth_invariants"

_FENCED_RE = re.compile(
    r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]{0,3}\1[ \t]*$"
)
_INLINE_CODE_RE = re.compile(r"``[^`\n]+``|`[^`\n]+`")
_REL_LINK_RE = re.compile(r'(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')

ACTIVE_DOC_ROOT_FILES = [
    "README.md",
    "ANNOUNCEMENT.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "ROADMAP.md",
]
ACTIVE_DOC_DIRS = ["docs", "press"]
SKIP_PREFIXES = (
    "docs/api/",
    "docs/reports/",
    "docs/design/AUDIT_",
    "docs/V1_",
    "docs/V1.",
    "docs/V14_",
)
DUPLICATE_PARA_SKIP_FILES = {
    "docs/reference/stdlib/shipped_exports.md",
}

# Tolerance on live codegen line-count figures in docs/DESIGN.md so minor C++ edits
# do not cause spurious doc churn, while real refactors (e.g. 118,470 vs 114,699 = 3.3%)
# fail loudly.
CODEGEN_LINE_COUNT_TOLERANCE = 0.02


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _mask_fences(text: str) -> str:
    return _FENCED_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def _extract_brace_block(text: str, open_brace_idx: int) -> str | None:
    """Return the substring inside balanced `{ ... }` starting at open_brace_idx."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    in_str = False
    str_ch = ""
    i = open_brace_idx
    n = len(text)
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == str_ch:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            in_str = True
            str_ch = c
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1:i]
        i += 1
    return None


def iter_active_docs(root: Path) -> list[Path]:
    docs: list[Path] = []
    for name in ACTIVE_DOC_ROOT_FILES:
        p = root / name
        if p.is_file():
            docs.append(p)
    for dname in ACTIVE_DOC_DIRS:
        base = root / dname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.md")):
            rel = p.relative_to(root).as_posix()
            if rel.startswith(SKIP_PREFIXES):
                continue
            docs.append(p)
    return sorted(set(docs))


def check_duplicate_paragraphs(root: Path) -> list[dict]:
    """Flag consecutive or skip-1 identical prose paragraphs (>= 100 chars) within a section."""
    findings: list[dict] = []
    for p in iter_active_docs(root):
        rel = p.relative_to(root).as_posix()
        if rel in DUPLICATE_PARA_SKIP_FILES:
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        masked = _mask_fences(raw)
        sections: list[list[tuple[int, str]]] = [[]]
        cur_lines: list[str] = []
        cur_start = 1

        def flush() -> None:
            nonlocal cur_lines
            if cur_lines:
                para = "\n".join(cur_lines).strip()
                if (
                    len(para) >= 100
                    and not para.startswith(("|", "#", "<!--", "---", "***"))
                    and not para.startswith(("See [", "Declared by ["))
                ):
                    sections[-1].append((cur_start, para))
                cur_lines = []

        for idx, line in enumerate(masked.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                flush()
                sections.append([])
                continue
            if not stripped:
                flush()
                continue
            if not cur_lines:
                cur_start = idx
            cur_lines.append(line)
        flush()

        for sec in sections:
            for i in range(len(sec)):
                ln_a, para_a = sec[i]
                for step in (1, 2):
                    if i + step < len(sec) and sec[i + step][1] == para_a:
                        ln_b = sec[i + step][0]
                        findings.append({
                            "check": "duplicate_paragraph",
                            "doc": rel,
                            "line": ln_b,
                            "detail": (
                                f"paragraph at line {ln_b} duplicates line {ln_a} "
                                f"in the same section: {para_a[:80]!r}"
                            ),
                        })
                        break
    return findings


def check_malformed_emphasis(root: Path) -> list[dict]:
    """Flag quadruple-or-more asterisk emphasis wrappers (`****token****`) outside code."""
    findings: list[dict] = []
    pat = re.compile(r"\*{4,}[^*\s\n][^*\n]*?\*{2,}")
    for p in iter_active_docs(root):
        rel = p.relative_to(root).as_posix()
        raw = p.read_text(encoding="utf-8", errors="replace")
        masked = _mask_fences(raw)
        for idx, line in enumerate(masked.splitlines(), 1):
            if re.fullmatch(r"\s*\*+\s*", line):
                continue
            cleaned = _INLINE_CODE_RE.sub("", line)
            for m in pat.finditer(cleaned):
                findings.append({
                    "check": "malformed_emphasis",
                    "doc": rel,
                    "line": idx,
                    "detail": f"malformed quadruple-asterisk emphasis: {m.group(0)!r}",
                })
    return findings


def check_design_codegen_module_count(root: Path) -> list[dict]:
    """Verify docs/DESIGN.md present-tense codegen module & line counts match lib/backend/**/*codegen*.cpp."""
    findings: list[dict] = []
    design = root / "docs" / "DESIGN.md"
    backend = root / "lib" / "backend"
    if not design.is_file() or not backend.is_dir():
        return findings
    cg_files = sorted(backend.rglob("*codegen*.cpp"))
    if not cg_files:
        return [{
            "check": "anchor_missing",
            "doc": "docs/DESIGN.md",
            "line": 0,
            "detail": "no lib/backend/**/*codegen*.cpp files found; codegen count gate cannot verify",
        }]
    actual_modules = len(cg_files)
    actual_lines = sum(len(f.read_text(encoding="utf-8", errors="replace").splitlines()) for f in cg_files)
    text = design.read_text(encoding="utf-8", errors="replace")

    mod_patterns = [
        re.compile(r"\b([0-9]+)\s+speciali[sz]ed\s+(?:`\*codegen\*\.cpp`\s+)?codegen\s+modules\b", re.I),
        re.compile(r"\b([0-9]+)\s+speciali[sz]ed\s+`\*codegen\*\.cpp`\s+modules\b", re.I),
        re.compile(r"^\|\s*LLVM backend \(main \+ modules\)\s*\|[^|]+\|\s*([0-9]+)\s*\|", re.M),
    ]
    matched_mod = 0
    for pat in mod_patterns:
        for m in pat.finditer(text):
            matched_mod += 1
            claimed = int(m.group(1))
            if claimed != actual_modules:
                findings.append({
                    "check": "design_codegen_module_count",
                    "doc": "docs/DESIGN.md",
                    "line": _line_of(text, m.start()),
                    "detail": (
                        f"claimed {claimed} codegen modules, actual lib/backend/**/*codegen*.cpp "
                        f"count is {actual_modules} ({m.group(0).strip()!r})"
                    ),
                })
    if matched_mod == 0:
        findings.append({
            "check": "anchor_missing",
            "doc": "docs/DESIGN.md",
            "line": 0,
            "detail": "no codegen module count claim matched in docs/DESIGN.md (anchor drifted)",
        })

    line_patterns = [
        re.compile(r"speciali[sz]ed\s+codegen\s+modules\s*\(([0-9,]+)\s+lines\)", re.I),
        re.compile(r"speciali[sz]ed\s+`\*codegen\*\.cpp`\s+modules\s+totalling\s+([0-9,]+)\s+lines", re.I),
        re.compile(r"^\|\s*LLVM backend \(main \+ modules\)\s*\|\s*~?([0-9,]+)\s*\|", re.M),
    ]
    matched_lines = 0
    for pat in line_patterns:
        for m in pat.finditer(text):
            matched_lines += 1
            claimed_lines = int(m.group(1).replace(",", ""))
            if actual_lines > 0 and abs(claimed_lines - actual_lines) / actual_lines > CODEGEN_LINE_COUNT_TOLERANCE:
                findings.append({
                    "check": "design_codegen_line_count",
                    "doc": "docs/DESIGN.md",
                    "line": _line_of(text, m.start()),
                    "detail": (
                        f"claimed {claimed_lines:,} codegen lines vs live {actual_lines:,} "
                        f"(exceeds {int(CODEGEN_LINE_COUNT_TOLERANCE * 100)}% tolerance)"
                    ),
                })
    if matched_lines == 0:
        findings.append({
            "check": "anchor_missing",
            "doc": "docs/DESIGN.md",
            "line": 0,
            "detail": "no codegen line-count claim matched in docs/DESIGN.md (anchor drifted)",
        })
    return findings


def check_ci_workflow_action_versions(root: Path) -> list[dict]:
    """Verify docs/breakdown/CI_CD.md artifact action versions match .github/workflows/ci.yml (and release.yml)."""
    findings: list[dict] = []
    ci_doc = root / "docs" / "breakdown" / "CI_CD.md"
    ci_wf = root / ".github" / "workflows" / "ci.yml"
    rel_wf = root / ".github" / "workflows" / "release.yml"
    if not ci_doc.is_file() or (not ci_wf.is_file() and not rel_wf.is_file()):
        return findings

    primary_wf = ci_wf if ci_wf.is_file() else rel_wf
    primary_rel = primary_wf.relative_to(root).as_posix()
    wf_text = primary_wf.read_text(encoding="utf-8", errors="replace")
    doc_text = ci_doc.read_text(encoding="utf-8", errors="replace")

    matched_any_doc_action = False
    for action in ("actions/upload-artifact", "actions/download-artifact"):
        wf_vers = Counter(re.findall(re.escape(action) + r"@(v[0-9]+)", wf_text))
        if not wf_vers and rel_wf.is_file() and primary_wf != rel_wf:
            wf_vers = Counter(re.findall(re.escape(action) + r"@(v[0-9]+)", rel_wf.read_text(encoding="utf-8", errors="replace")))
        if not wf_vers:
            continue
        canonical = wf_vers.most_common(1)[0][0]
        for m in re.finditer(re.escape(action) + r"@(v[0-9]+)", doc_text):
            matched_any_doc_action = True
            found = m.group(1)
            if found != canonical:
                findings.append({
                    "check": "ci_workflow_action_version",
                    "doc": "docs/breakdown/CI_CD.md",
                    "line": _line_of(doc_text, m.start()),
                    "detail": f"recommends {action}@{found}, but {primary_rel} uses {action}@{canonical}",
                })
    if not matched_any_doc_action:
        findings.append({
            "check": "anchor_missing",
            "doc": "docs/breakdown/CI_CD.md",
            "line": 0,
            "detail": "no actions/upload-artifact or download-artifact reference matched in docs/breakdown/CI_CD.md",
        })
    return findings


def check_developer_tools_truth(root: Path) -> list[dict]:
    """Verify docs/breakdown/DEVELOPER_TOOLS.md against tools/lsp/eshkol_lsp.cpp and §6 references."""
    findings: list[dict] = []
    doc_path = root / "docs" / "breakdown" / "DEVELOPER_TOOLS.md"
    lsp_path = root / "tools" / "lsp" / "eshkol_lsp.cpp"
    if not doc_path.is_file() or not lsp_path.is_file():
        return findings

    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
    lsp_text = lsp_path.read_text(encoding="utf-8", errors="replace")

    # 1. Extract actual get_doc() map entry count using balanced braces (indent-independent)
    m_fn_head = re.search(r"get_doc\s*\([^)]*\)\s*\{", lsp_text)
    fn_body = _extract_brace_block(lsp_text, m_fn_head.end() - 1) if m_fn_head else None
    if fn_body is None:
        findings.append({
            "check": "anchor_missing",
            "doc": "tools/lsp/eshkol_lsp.cpp",
            "line": 0,
            "detail": "could not locate get_doc() body in tools/lsp/eshkol_lsp.cpp",
        })
    else:
        entries = re.findall(r'^\s*\{"([^"]+)",\s*"', fn_body, re.M)
        if not entries:
            findings.append({
                "check": "anchor_missing",
                "doc": "tools/lsp/eshkol_lsp.cpp",
                "line": 0,
                "detail": "get_doc() matched in tools/lsp/eshkol_lsp.cpp but extracted 0 entries",
            })
        else:
            actual_entries = len(entries)
            m_claim = re.search(
                r"`get_doc\(\)`\s+map\*\*:\s*([0-9]+)\s+entries\s+with[^\n:]*:\s*([^\n]+)",
                doc_text,
            )
            if not m_claim:
                findings.append({
                    "check": "anchor_missing",
                    "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                    "line": 0,
                    "detail": "could not locate `get_doc()` map entry-count claim in docs/breakdown/DEVELOPER_TOOLS.md",
                })
            else:
                stated = int(m_claim.group(1))
                listed = re.findall(r"`([^`]+)`", m_claim.group(2))
                ln = _line_of(doc_text, m_claim.start())
                if stated != actual_entries:
                    findings.append({
                        "check": "lsp_get_doc_count",
                        "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                        "line": ln,
                        "detail": f"get_doc() map claims {stated} entries, actual tools/lsp/eshkol_lsp.cpp has {actual_entries}",
                    })
                if listed and len(listed) != stated:
                    findings.append({
                        "check": "lsp_get_doc_list_self_consistency",
                        "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                        "line": ln,
                        "detail": f"get_doc() claims {stated} entries but enumerates {len(listed)} names on the same line",
                    })

    # 2. Verify §6 Implementation References table (file exists, range within EOF, cited symbol in range)
    m_sec = re.search(r"^## 6\. Implementation References\b([\s\S]*?)(?=^## |\Z)", doc_text, re.M)
    if not m_sec:
        findings.append({
            "check": "anchor_missing",
            "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
            "line": 0,
            "detail": "could not locate '## 6. Implementation References' section in docs/breakdown/DEVELOPER_TOOLS.md",
        })
    else:
        sec_off = m_sec.start(1)
        row_re = re.compile(
            r"^\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|\s*([0-9]+)(?:[–-]([0-9]+))?(?:\s*\(`([^`]+)`\))?\s*\|",
            re.M,
        )
        rows_checked = 0
        for m in row_re.finditer(m_sec.group(1)):
            rows_checked += 1
            rel_src = m.group(2).strip()
            s_ln = int(m.group(3))
            e_ln = int(m.group(4)) if m.group(4) else s_ln
            sym = m.group(5)
            doc_ln = _line_of(doc_text, sec_off + m.start())
            src_path = root / rel_src
            if not src_path.is_file():
                findings.append({
                    "check": "impl_ref_missing_file",
                    "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                    "line": doc_ln,
                    "detail": f"cited source file does not exist: {rel_src}",
                })
                continue
            src_lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if s_ln < 1 or e_ln > len(src_lines) or s_ln > e_ln:
                findings.append({
                    "check": "impl_ref_line_oob",
                    "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                    "line": doc_ln,
                    "detail": f"{rel_src}:{s_ln}-{e_ln} out of bounds (file has {len(src_lines)} lines)",
                })
                continue
            if sym:
                sym_core = sym.rstrip("()[]")
                window = "\n".join(src_lines[max(0, s_ln - 1):min(len(src_lines), e_ln)])
                if sym_core not in window:
                    findings.append({
                        "check": "impl_ref_symbol_drift",
                        "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                        "line": doc_ln,
                        "detail": f"symbol `{sym}` not found in {rel_src}:{s_ln}-{e_ln}",
                    })
        if rows_checked == 0:
            findings.append({
                "check": "anchor_missing",
                "doc": "docs/breakdown/DEVELOPER_TOOLS.md",
                "line": _line_of(doc_text, m_sec.start()),
                "detail": "no table rows parsed in '## 6. Implementation References'",
            })
    return findings


def check_package_manager_clean_contract(root: Path) -> list[dict]:
    """Verify PACKAGE_MANAGER.md remove section does not misstate what cmd_clean deletes."""
    findings: list[dict] = []
    doc_path = root / "docs" / "breakdown" / "PACKAGE_MANAGER.md"
    src_path = root / "tools" / "pkg" / "eshkol_pkg.cpp"
    if not doc_path.is_file() or not src_path.is_file():
        return findings
    src_text = src_path.read_text(encoding="utf-8", errors="replace")
    m_head = re.search(r"\bcmd_clean\s*\([^)]*\)\s*\{", src_text)
    clean_body = _extract_brace_block(src_text, m_head.end() - 1) if m_head else None
    if clean_body is None:
        return [{
            "check": "anchor_missing",
            "doc": "tools/pkg/eshkol_pkg.cpp",
            "line": 0,
            "detail": "could not locate cmd_clean() body in tools/pkg/eshkol_pkg.cpp",
        }]
    if "cache" in clean_body.lower():
        return findings
    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
    m_rem = re.search(r"^### `eshkol-pkg remove`([\s\S]*?)(?=^### |\Z)", doc_text, re.M)
    if not m_rem:
        return [{
            "check": "anchor_missing",
            "doc": "docs/breakdown/PACKAGE_MANAGER.md",
            "line": 0,
            "detail": "could not locate '### `eshkol-pkg remove`' section in docs/breakdown/PACKAGE_MANAGER.md",
        }]
    body = m_rem.group(1)
    m_bad = re.search(r"use `eshkol-pkg clean`", body, re.I)
    if m_bad:
        findings.append({
            "check": "pkg_clean_cache_contradiction",
            "doc": "docs/breakdown/PACKAGE_MANAGER.md",
            "line": _line_of(doc_text, m_rem.start(1) + m_bad.start()),
            "detail": "eshkol-pkg remove advises `eshkol-pkg clean` for cache reclamation, but tools/pkg/eshkol_pkg.cpp::cmd_clean only removes build/",
        })
    return findings


def check_knowledge_base_struct_sync(root: Path) -> list[dict]:
    """Verify docs/breakdown/TYPE_SYSTEM.md eshkol_knowledge_base_t matches inc/eshkol/core/logic.h."""
    findings: list[dict] = []
    doc_path = root / "docs" / "breakdown" / "TYPE_SYSTEM.md"
    hdr_path = root / "inc" / "eshkol" / "core" / "logic.h"
    if not doc_path.is_file() or not hdr_path.is_file():
        return findings
    hdr_text = hdr_path.read_text(encoding="utf-8", errors="replace")
    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")

    struct_re = re.compile(
        r"typedef\s+struct\s+eshkol_knowledge_base\s*\{([\s\S]*?)\}\s*eshkol_knowledge_base_t;"
    )
    m_hdr = struct_re.search(hdr_text)
    m_doc = struct_re.search(doc_text)
    if not m_hdr:
        return [{
            "check": "anchor_missing",
            "doc": "inc/eshkol/core/logic.h",
            "line": 0,
            "detail": "could not locate eshkol_knowledge_base_t in inc/eshkol/core/logic.h",
        }]
    if not m_doc:
        return [{
            "check": "anchor_missing",
            "doc": "docs/breakdown/TYPE_SYSTEM.md",
            "line": 0,
            "detail": "could not locate eshkol_knowledge_base_t snippet in docs/breakdown/TYPE_SYSTEM.md",
        }]

    def extract_fields(body: str) -> list[str]:
        cleaned = re.sub(r"/\*[\s\S]*?\*/", "", body)
        cleaned = re.sub(r"//[^\n]*", "", cleaned)
        fields: list[str] = []
        for stmt in cleaned.split(";"):
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stmt)
            if toks:
                fields.append(toks[-1])
        return fields

    hdr_fields = extract_fields(m_hdr.group(1))
    doc_fields = extract_fields(m_doc.group(1))
    if hdr_fields != doc_fields:
        findings.append({
            "check": "kb_struct_field_drift",
            "doc": "docs/breakdown/TYPE_SYSTEM.md",
            "line": _line_of(doc_text, m_doc.start()),
            "detail": f"eshkol_knowledge_base_t fields {doc_fields} != inc/eshkol/core/logic.h {hdr_fields}",
        })
    if "pred_index" in hdr_fields:
        m_stale = re.search(r"v1\.2\s+will\s+add\s+predicate\s+indexing", doc_text, re.I)
        if m_stale:
            findings.append({
                "check": "kb_stale_future_tense",
                "doc": "docs/breakdown/TYPE_SYSTEM.md",
                "line": _line_of(doc_text, m_stale.start()),
                "detail": "stale future-tense claim ('v1.2 will add predicate indexing') although pred_index is already in inc/eshkol/core/logic.h",
            })
    return findings


def check_weight_matrix_arena_bump(root: Path) -> list[dict]:
    """Verify VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md OP_PACK_REST bump claim matches weight_matrices.c."""
    findings: list[dict] = []
    doc_path = root / "docs" / "breakdown" / "VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md"
    src_path = root / "lib" / "backend" / "weight_matrices.c"
    if not doc_path.is_file() or not src_path.is_file():
        return findings
    src_text = src_path.read_text(encoding="utf-8", errors="replace")
    m_head = re.search(r"case\s+OP_PACK_REST\s*:\s*\{", src_text)
    case_body = _extract_brace_block(src_text, m_head.end() - 1) if m_head else None
    if case_body is None or "S_ARENA_NEXT" not in case_body:
        return [{
            "check": "anchor_missing",
            "doc": "lib/backend/weight_matrices.c",
            "line": 0,
            "detail": "could not locate case OP_PACK_REST S_ARENA_NEXT update in lib/backend/weight_matrices.c",
        }]
    if "MEM_SIZE - n_fixed" not in case_body:
        return findings
    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
    m_bad = re.search(r"by\s+5\s+for\s+the\s+bounded\s+list-construction\s+path", doc_text, re.I)
    if m_bad:
        findings.append({
            "check": "weight_matrix_pack_rest_bump",
            "doc": "docs/breakdown/VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md",
            "line": _line_of(doc_text, m_bad.start()),
            "detail": "claims +5 arena bump for bounded list construction, but lib/backend/weight_matrices.c::OP_PACK_REST advances S_ARENA_NEXT by count = MEM_SIZE - n_fixed (at most 4)",
        })
    return findings


def check_relative_links(root: Path) -> list[dict]:
    """Verify relative Markdown links across active docs resolve to existing paths."""
    findings: list[dict] = []
    for p in iter_active_docs(root):
        rel = p.relative_to(root).as_posix()
        raw = p.read_text(encoding="utf-8", errors="replace")
        masked = _mask_fences(raw)
        for idx, line in enumerate(masked.splitlines(), 1):
            cleaned = _INLINE_CODE_RE.sub("", line)
            for m in _REL_LINK_RE.finditer(cleaned):
                target = m.group(1).strip()
                if target.startswith((
                    "http://", "https://", "mailto:", "#", "data:",
                    "javascript:", "file://", "/course-kit/",
                )):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0]
                if not path_part:
                    continue
                if path_part.startswith("/"):
                    resolved = (root / path_part.lstrip("/")).resolve()
                else:
                    resolved = (p.parent / path_part).resolve()
                if not resolved.exists():
                    findings.append({
                        "check": "broken_relative_link",
                        "doc": rel,
                        "line": idx,
                        "detail": f"broken relative link target: {target!r}",
                    })
    return findings


def run_all_checks(root: Path) -> dict:
    checks = [
        ("duplicate_paragraphs", check_duplicate_paragraphs),
        ("malformed_emphasis", check_malformed_emphasis),
        ("design_codegen_module_count", check_design_codegen_module_count),
        ("ci_workflow_action_versions", check_ci_workflow_action_versions),
        ("developer_tools_truth", check_developer_tools_truth),
        ("package_manager_clean_contract", check_package_manager_clean_contract),
        ("knowledge_base_struct_sync", check_knowledge_base_struct_sync),
        ("weight_matrix_arena_bump", check_weight_matrix_arena_bump),
        ("relative_links", check_relative_links),
    ]
    findings: list[dict] = []
    per_check: dict[str, int] = {}
    for name, fn in checks:
        hits = fn(root)
        per_check[name] = len(hits)
        findings.extend(hits)
    return {
        "passed": not findings,
        "checks_run": len(checks),
        "per_check": per_check,
        "findings": findings,
    }


def emit_trace(trace_dir: Path, status: str, snippet: str) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    out = trace_dir / TRACE_BASENAME
    event = {
        "kind": "eshkol_smoke",
        "name": PROBE_ID,
        "value": status,
        "snippet": snippet[:2000],
        "confidence": 1.0,
    }
    out.write_text(json.dumps(event, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def self_test() -> bool:
    print("check_doc_truth_invariants.py self-test:")
    all_ok = True

    def write(base: Path, rel: str, content: str) -> None:
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def seed_green(base: Path) -> None:
        write(base, "lib/backend/a_codegen.cpp", "\n".join(f"// a{i}" for i in range(50)) + "\n")
        write(base, "lib/backend/b_codegen.cpp", "\n".join(f"// b{i}" for i in range(50)) + "\n")
        write(base, ".github/workflows/ci.yml", "uses: actions/upload-artifact@v7\nuses: actions/download-artifact@v8\n")
        write(base, ".github/workflows/release.yml", "uses: actions/upload-artifact@v7\nuses: actions/download-artifact@v8\n")
        write(base, "tools/lsp/eshkol_lsp.cpp", (
            "class Lsp {\n"
            "    static std::string get_doc(const std::string& name) {\n"
            '        static const std::unordered_map<std::string, std::string> docs = {\n'
            '            {"define", "def"},\n'
            '            {"lambda", "lam"},\n'
            "        };\n"
            '        return "";\n'
            "    }\n"
            "};\n"
        ))
        write(base, "tools/pkg/eshkol_pkg.cpp", (
            "int cmd_clean(int argc, char* argv[]) {\n"
            '    fs::remove_all(dir / "build");\n'
            "    return 0;\n"
            "}\n"
        ))
        write(base, "inc/eshkol/core/logic.h", (
            "typedef struct eshkol_knowledge_base {\n"
            "    uint32_t num_facts;\n"
            "    uint32_t capacity;\n"
            "    eshkol_fact_t** facts;\n"
            "    void* pred_index;\n"
            "} eshkol_knowledge_base_t;\n"
        ))
        write(base, "lib/backend/weight_matrices.c", (
            "case OP_PACK_REST: {\n"
            "    int count = MEM_SIZE - n_fixed;\n"
            "    next->s[S_ARENA_NEXT] = (float)(base + count);\n"
            "    break;\n"
            "}\n"
        ))
        write(base, "docs/TARGET.md", "# Target\n")
        write(base, "docs/DESIGN.md", (
            "LLVM IR Generation  2 specialised codegen modules (100 lines)\n"
            "| LLVM backend (main + modules) | ~100 | 2 |\n"
            "See [Target](TARGET.md).\n"
        ))
        write(base, "docs/breakdown/CI_CD.md", "5. Upload artefacts with `actions/upload-artifact@v7`\n")
        write(base, "docs/breakdown/DEVELOPER_TOOLS.md", (
            "1. **`get_doc()` map**: 2 entries with full docs for: `define`, `lambda`.\n\n"
            "## 6. Implementation References\n\n"
            "| Component | File | Key Lines |\n|---|---|---|\n"
            "| Hover docs | `tools/lsp/eshkol_lsp.cpp` | 2–8 (`get_doc()`) |\n"
        ))
        write(base, "docs/breakdown/PACKAGE_MANAGER.md", (
            "### `eshkol-pkg remove`\nRemove cache manually (`eshkol-pkg clean` only removes `build/`).\n"
        ))
        write(base, "docs/breakdown/TYPE_SYSTEM.md", (
            "```c\ntypedef struct eshkol_knowledge_base {\n"
            "    uint32_t num_facts;\n    uint32_t capacity;\n"
            "    eshkol_fact_t** facts;\n    void* pred_index;\n"
            "} eshkol_knowledge_base_t;\n```\n"
        ))
        write(base, "docs/breakdown/VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md", (
            "Advances by `4 - n_fixed` for the bounded list-construction path.\n"
        ))

    def run_case(name: str, mutate_fn, expect_pass: bool, expect_check: str | None = None) -> None:
        nonlocal all_ok
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".selftest-doc-truth-") as td:
            base = Path(td)
            seed_green(base)
            if mutate_fn:
                mutate_fn(base)
            res = run_all_checks(base)
            ok = (res["passed"] == expect_pass)
            if expect_check and not expect_pass:
                ok = ok and any(f["check"] == expect_check for f in res["findings"])
            all_ok = all_ok and ok
            print(f"  [{'OK' if ok else 'GATE IS BROKEN'}] {name}: passed={res['passed']} findings={len(res['findings'])}")

    para = "This is a deliberately long paragraph exceeding one hundred characters so the duplicate paragraph detector fires when repeated verbatim."
    run_case("green_all_clean", None, True)
    run_case(
        "green_fenced_code_ignored_by_dups_emphasis_links",
        lambda b: write(b, "docs/FENCE.md", f"# F\n\n```md\n{para}\n\n{para}\n- ****#999**** [Nope](MISSING.md)\n```\n"),
        True,
    )
    run_case(
        "red_duplicate_paragraph_skip1",
        lambda b: write(b, "docs/DUP.md", f"# S\n\n{para}\n\nMiddle paragraph.\n\n{para}\n"),
        False, "duplicate_paragraph",
    )
    run_case(
        "red_malformed_quad_asterisks",
        lambda b: write(b, "docs/BAD.md", "- ****#134**** issue\n"),
        False, "malformed_emphasis",
    )
    run_case(
        "red_design_codegen_count_stale",
        lambda b: write(b, "docs/DESIGN.md", "39 specialized codegen modules (100 lines)\n"),
        False, "design_codegen_module_count",
    )
    run_case(
        "red_design_codegen_line_count_stale",
        lambda b: write(b, "docs/DESIGN.md", "2 specialised codegen modules (150 lines)\n"),
        False, "design_codegen_line_count",
    )
    run_case(
        "red_ci_upload_artifact_stale",
        lambda b: write(b, "docs/breakdown/CI_CD.md", "Upload with `actions/upload-artifact@v4`\n"),
        False, "ci_workflow_action_version",
    )
    run_case(
        "red_lsp_get_doc_count_stale",
        lambda b: write(
            b, "docs/breakdown/DEVELOPER_TOOLS.md",
            "1. **`get_doc()` map**: 16 entries with full docs for: `define`, `lambda`.\n\n"
            "## 6. Implementation References\n\n| Hover | `tools/lsp/eshkol_lsp.cpp` | 2–8 (`get_doc()`) |\n",
        ),
        False, "lsp_get_doc_count",
    )
    run_case(
        "red_impl_ref_symbol_drifted",
        lambda b: write(
            b, "docs/breakdown/DEVELOPER_TOOLS.md",
            "1. **`get_doc()` map**: 2 entries with full docs for: `define`, `lambda`.\n\n"
            "## 6. Implementation References\n\n| Hover | `tools/lsp/eshkol_lsp.cpp` | 1–1 (`get_doc()`) |\n",
        ),
        False, "impl_ref_symbol_drift",
    )
    run_case(
        "red_impl_ref_line_oob",
        lambda b: write(
            b, "docs/breakdown/DEVELOPER_TOOLS.md",
            "1. **`get_doc()` map**: 2 entries with full docs for: `define`, `lambda`.\n\n"
            "## 6. Implementation References\n\n| Hover | `tools/lsp/eshkol_lsp.cpp` | 1–999 (`get_doc()`) |\n",
        ),
        False, "impl_ref_line_oob",
    )
    run_case(
        "red_impl_ref_missing_file",
        lambda b: write(
            b, "docs/breakdown/DEVELOPER_TOOLS.md",
            "1. **`get_doc()` map**: 2 entries with full docs for: `define`, `lambda`.\n\n"
            "## 6. Implementation References\n\n| Ghost | `tools/lsp/nonexistent.cpp` | 1–5 (`foo()`) |\n",
        ),
        False, "impl_ref_missing_file",
    )
    run_case(
        "red_pkg_clean_cache_contradiction",
        lambda b: write(
            b, "docs/breakdown/PACKAGE_MANAGER.md",
            "### `eshkol-pkg remove`\nTo reclaim disk space, use `eshkol-pkg clean` or remove cache.\n",
        ),
        False, "pkg_clean_cache_contradiction",
    )
    run_case(
        "red_kb_struct_missing_pred_index",
        lambda b: write(
            b, "docs/breakdown/TYPE_SYSTEM.md",
            "```c\ntypedef struct eshkol_knowledge_base {\n"
            "    uint32_t num_facts;\n    uint32_t capacity;\n    eshkol_fact_t** facts;\n"
            "} eshkol_knowledge_base_t;\n```\n",
        ),
        False, "kb_struct_field_drift",
    )
    run_case(
        "red_kb_stale_future_tense",
        lambda b: write(
            b, "docs/breakdown/TYPE_SYSTEM.md",
            "v1.2 will add predicate indexing.\n```c\ntypedef struct eshkol_knowledge_base {\n"
            "    uint32_t num_facts;\n    uint32_t capacity;\n    eshkol_fact_t** facts;\n    void* pred_index;\n"
            "} eshkol_knowledge_base_t;\n```\n",
        ),
        False, "kb_stale_future_tense",
    )
    run_case(
        "red_weight_matrix_plus5_list_bump",
        lambda b: write(
            b, "docs/breakdown/VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md",
            "increments by 5 for the bounded list-construction path.\n",
        ),
        False, "weight_matrix_pack_rest_bump",
    )
    run_case(
        "red_broken_relative_link",
        lambda b: write(
            b, "docs/DESIGN.md",
            "LLVM IR Generation  2 specialised codegen modules (100 lines)\n"
            "| LLVM backend (main + modules) | ~100 | 2 |\n"
            "See [Missing](DOES_NOT_EXIST.md).\n",
        ),
        False, "broken_relative_link",
    )
    run_case(
        "red_anchor_missing_fails_closed",
        lambda b: write(b, "tools/pkg/eshkol_pkg.cpp", "// refactored away without cmd_clean\n"),
        False, "anchor_missing",
    )

    print("self-test: PASS" if all_ok else "self-test: FAIL")
    return all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--format", choices=("text", "json"), default="text")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return 0 if self_test() else 1

    result = run_all_checks(REPO_ROOT)
    status = "PASS" if result["passed"] else "FAIL"
    if not args.no_trace:
        snippet = (
            f"{result['checks_run']} doc-truth invariant checks PASS"
            if result["passed"]
            else f"{len(result['findings'])} finding(s): "
            + "; ".join(f"{f['doc']}:{f['line']} [{f['check']}]" for f in result["findings"][:5])
        )
        emit_trace(args.trace_dir, status, snippet)

    if args.format == "json":
        print(json.dumps({"status": status, **result}, indent=2))
    else:
        print(f"{PROBE_ID}: {status}")
        print(f"  checks run : {result['checks_run']} ({', '.join(result['per_check'].keys())})")
        if result["findings"]:
            print(f"  FINDINGS ({len(result['findings'])}):")
            for f in result["findings"]:
                print(f"    - {f['doc']}:{f['line']} [{f['check']}] {f['detail']}")
        else:
            print("  all structural and source-bound doc-truth invariants hold")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
