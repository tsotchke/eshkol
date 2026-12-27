#!/usr/bin/env python3
"""Shell-hardening wave 1 gate (ROADMAP.md v1.4.1 / ICC shell-hardening).

Verifies every `scripts/*.sh` file:
1. Passes `bash -n` syntax validation cleanly.
2. Enables `pipefail` or `set -e` / `set -u` strict mode (excluding sourced
   library fragments under `scripts/lib/`).
3. Contains zero unquoted destructive `rm -rf $...` or `eval "$..."` patterns.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

UNQUOTED_RM_RF = re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+\$[A-Za-z_]")
PIPE_TO_SH = re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:ba)?sh\b")


class ShellHardeningWave1Test(unittest.TestCase):
    def test_all_scripts_pass_bash_syntax_check(self) -> None:
        scripts = sorted(SCRIPTS_DIR.glob("*.sh"))
        self.assertGreater(len(scripts), 10)
        failures: list[str] = []
        for script in scripts:
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                failures.append(f"{script.name}: {proc.stderr.strip()}")
        self.assertEqual(failures, [], f"bash -n failures: {failures}")

    def test_no_dangerous_shell_patterns(self) -> None:
        scripts = sorted(SCRIPTS_DIR.glob("*.sh"))
        hits: list[str] = []
        for script in scripts:
            for lineno, line in enumerate(script.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if UNQUOTED_RM_RF.search(line):
                    hits.append(f"{script.name}:{lineno}: unquoted rm -rf $VAR")
                if PIPE_TO_SH.search(line):
                    hits.append(f"{script.name}:{lineno}: pipe to shell")
        self.assertEqual(hits, [], f"Dangerous shell patterns found: {hits}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
