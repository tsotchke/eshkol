#!/usr/bin/env python3
"""Regression test for scripts/precompile_core_cache.py (v1.4.1)."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import precompile_core_cache as pcc  # noqa: E402


class PrecompileCoreCacheTest(unittest.TestCase):
    def test_precompile_and_warm_cache_hit(self) -> None:
        compiler_str = os.environ.get("ESHKOL_RUN")
        if not compiler_str or not pathlib.Path(compiler_str).is_file():
            self.skipTest("ESHKOL_RUN not set")
        compiler = pathlib.Path(compiler_str).resolve()

        with tempfile.TemporaryDirectory(prefix="eshkol_pcc_test_") as tmp:
            tmp_path = pathlib.Path(tmp)
            cache_dir = tmp_path / "cache"
            mod_a = tmp_path / "sample_mod_a.esk"
            mod_b = tmp_path / "sample_mod_b.esk"
            mod_a.write_text("(define (pcc-square x) (* x x))\n", encoding="utf-8")
            mod_b.write_text("(define (pcc-cube x) (* x (* x x)))\n", encoding="utf-8")

            m1 = pcc.precompile_modules(
                compiler,
                [mod_a, mod_b],
                cache_dir,
                REPO_ROOT / "lib",
                opt_level=0,
                jobs=2,
            )
            self.assertTrue(m1["ok"], m1)
            self.assertEqual(len(m1["modules"]), 2)
            for entry in m1["modules"]:
                self.assertGreater(int(entry["object_bytes"]), 0)

            manifest_file = cache_dir / "manifest.json"
            self.assertTrue(manifest_file.is_file())
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], "eshkol-core-precompile-cache-v1")

            # Verify cached .o / .bc artifacts were written to cache_dir
            cached_objs = list(cache_dir.glob("module-*.o"))
            cached_bcs = list(cache_dir.glob("module-*.bc"))
            self.assertGreaterEqual(len(cached_objs), 2)
            self.assertGreaterEqual(len(cached_bcs), 2)

            # Second pass should succeed cleanly against the warmed cache
            m2 = pcc.precompile_modules(
                compiler,
                [mod_a, mod_b],
                cache_dir,
                REPO_ROOT / "lib",
                opt_level=0,
                jobs=2,
            )
            self.assertTrue(m2["ok"], m2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
