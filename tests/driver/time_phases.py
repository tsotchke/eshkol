"""POSIX integration checks for the eshkol-run phase and backend options."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(driver):
    driver = Path(driver).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "a.esk").write_text("(display 42) (newline)\n")
        linker = root / "test-linker"
        linker.write_text("#!/bin/sh\nexec sleep 3\n")
        linker.chmod(0o700)
        results = {}

        def invoke(label, flags, success=True, **env):
            libs = (
                ["-L", driver.parent, "-I", driver.parent.parent / "lib"]
                if label == "fatal-link"
                else ["-n"]
            )
            command = [driver, "-r", *libs, *flags.split(), "a.esk"]
            cache = root / ("native" if label == "hit" else label)
            proc = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=18,
                env={
                    **os.environ,
                    "ESHKOL_JIT_CACHE_DIR": str(cache),
                    "ESHKOL_JIT_CACHE": "1",
                    **env,
                },
            )
            events = [
                json.loads(line)
                for line in proc.stderr.splitlines()
                if line.startswith("{")
            ]
            assert all(e["elapsed_ns"] >= 0 for e in events)
            assert (proc.returncode == 0) == success, (label, proc.stderr)
            assert proc.stdout.strip() == ("42" if success else ""), (
                label,
                proc.stdout,
            )
            results[label] = dict(exit=proc.returncode, events=events)
            return {e["phase"]: e["reason"] for e in events}, proc.stderr

        js = "--time-phases=json "
        items, err = invoke("default", "")
        assert not items and "[PHASE]" not in err
        items, err = invoke("text", "--time-phases")
        assert "[PHASE]" in err and "native-run" in err
        items, _ = invoke("native", js + "--backend native --compile-timeout 0")
        assert {
            "parse",
            "resolve-ast",
            "type-check",
            "irgen",
            "native-codegen",
            "llvm-opt",
            "link",
            "native-run",
            "cache-build",
        } <= items.keys(), items
        items, _ = invoke("hit", js + "--backend=native")
        assert set(items) == {"native-run"}, items
        items, _ = invoke("jit", js + "--backend jit")
        assert "jit-compile-and-run" in items and "cache-build" not in items
        items, _ = invoke(
            "disabled", js + "--backend native", False, ESHKOL_JIT_CACHE="0"
        )
        assert items["native-unavailable"] == "disabled"
        items, _ = invoke("fallback", js + "--backend auto", ESHKOL_JIT_CACHE="0")
        assert items["fallback-jit"] == "disabled"
        for policy in ("auto", "native"):
            items, _ = invoke(
                "timeout-" + policy,
                js + "--backend " + policy + " --compile-timeout 1",
                policy == "auto",
                ESHKOL_CXX_COMPILER=str(linker),
            )
            key = "fallback-jit" if policy == "auto" else "native-unavailable"
            assert items[key] == "compile-timeout", items
        # Direct executable link failures propagate the fatal link sentinel (#1029).
        # Both --backend native and --backend auto must fail closed without JIT fallback.
        items, _ = invoke(
            "direct-link",
            js + "--backend native",
            False,
            ESHKOL_CXX_COMPILER="/bin/false",
        )
        assert "fallback-jit" not in items and "jit-init" not in items
        items, _ = invoke(
            "fatal-link", js + "--backend auto", False, ESHKOL_CXX_COMPILER="/bin/false"
        )
        assert "fallback-jit" not in items and "jit-init" not in items
        for flag in (
            "--compile-timeout -1",
            "--compile-timeout 4294967296",
            "--compile-timeout 3x",
            "--backend foo",
            "--time-phases=yaml",
        ):
            invoke(flag, flag, False)
        return results


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=2))
