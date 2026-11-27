#!/usr/bin/env python3
"""Contract tests for the external browser VM module pack."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "scripts/generate_wasm_module_pack.py"


class WasmModulePackTest(unittest.TestCase):
    def test_pack_is_deterministic_and_relative(self):
        spec = importlib.util.spec_from_file_location("pack", GEN)
        pack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "modules.js"
            first = pack.render(ROOT)
            out.write_bytes(first)
            self.assertEqual(first, pack.render(ROOT))
            self.assertNotIn(str(ROOT).encode(), first)
            self.assertIn(b"core/sblc/relax.esk", first)
            self.assertIn(b"core/manifold.esk", first)
            self.assertIn(b"core/ad/taylor_models.esk", first)
            self.assertGreater(len(first), 500_000)
            self.assertLess(len(first), 5_000_000)

    def test_pack_sources_are_utf8_and_exist(self):
        spec = importlib.util.spec_from_file_location("pack", GEN)
        pack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        for rel in pack.module_paths(ROOT):
            source = (ROOT / "lib" / rel).read_text(encoding="utf-8")
            self.assertTrue(source)

    def test_node_loader_registers_pack_without_machine_paths(self):
        spec = importlib.util.spec_from_file_location("pack", GEN)
        pack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "eshkol-vm-modules.js"
            asset.write_bytes(pack.render(ROOT))
            probe = subprocess.run(
                ["node", "-e", f"const p=require({str(asset)!r}); "
                 "if(typeof p['core/sblc/relax.esk']!=='string') process.exit(1); "
                 "if(Object.keys(p).some(k=>k.includes('/Users/')||k.includes('/Volumes/'))) process.exit(2)"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)


if __name__ == "__main__":
    unittest.main()
