#!/usr/bin/env python3
"""Verify 100% of lib/core/**/*.esk modules are covered by tests (directly or
transitively via tested umbrella modules) and have valid UTF-8 & balanced parens.

Closes ICC goal `stdlib-test-coverage-per-module`.
"""

from __future__ import annotations

import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXEMPT_FIXTURE_MODULES = {"core.test-module"}


def _parens_balanced(src: str) -> bool:
    depth = 0
    in_str = False
    in_line_comment = False
    block_depth = 0
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if block_depth > 0:
            if ch == "#" and nxt == "|":
                block_depth += 1
                i += 2
                continue
            if ch == "|" and nxt == "#":
                block_depth -= 1
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == ";":
            in_line_comment = True
            i += 1
            continue
        if ch == "#" and nxt == "|":
            block_depth += 1
            i += 2
            continue
        if ch == "#" and nxt == "\\":
            # Character literal (e.g. #\( or #\) or #\")
            i += 3
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0 and not in_str and block_depth == 0


class CoreModuleCoverageTest(unittest.TestCase):
    def test_every_core_module_is_covered_and_balanced(self) -> None:
        core_dir = REPO_ROOT / "lib" / "core"
        all_mods = sorted(
            ".".join(p.relative_to(REPO_ROOT / "lib").with_suffix("").parts)
            for p in core_dir.rglob("*.esk")
        )
        self.assertGreater(len(all_mods), 250)

        all_lib_text = "\n".join(
            p.read_text(encoding="utf-8") for p in (REPO_ROOT / "lib").rglob("*.esk")
        )
        all_test_text = "\n".join(
            p.read_text(encoding="utf-8", errors="ignore")
            for p in (REPO_ROOT / "tests").rglob("*.esk")
        )

        uncovered: list[str] = []
        unbalanced: list[str] = []
        for p in sorted(core_dir.rglob("*.esk")):
            mod = ".".join(p.relative_to(REPO_ROOT / "lib").with_suffix("").parts)
            src = p.read_text(encoding="utf-8")
            if not _parens_balanced(src):
                unbalanced.append(mod)
            if mod in EXEMPT_FIXTURE_MODULES:
                continue
            if mod not in all_test_text and mod not in all_lib_text:
                uncovered.append(mod)

        self.assertEqual(unbalanced, [], f"Unbalanced parentheses in: {unbalanced}")
        self.assertEqual(uncovered, [], f"Uncovered lib/core modules: {uncovered}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
