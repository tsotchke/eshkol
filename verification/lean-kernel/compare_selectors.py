"""Re-export a monomorphic selector and compare con-ron with the Eshkol checker."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
DIGESTS = {
    "first": "d8605431ef5860bdaafd3875eb8102705f4f4fd7be065efe3f15d4f3340626d7",
    "renamed": "cd5a780d10ba7aa94faa780833ba842b0cbadd4b9b66a5ef703f4ae7e6dbd916",
    "wrong": "fad338b06a5c8a32d38ab9d87aba72de5f70256c89bfea9d687d5a945ffeade0",
    "bitCase": "bb86ce5521b0cf1c28c3071cc332bc155c6007dba2d70c7a55855ca332e2aa6b",
    "expected": "f19656753ff56c3769e628132b22396363ac1da09f3da546b37b15405e6aec50",
    "bitExpected": "f2fbdecd0143f878198bc7d98a570867cb750d6bdbeca8e019cd000c2f3f5105",
}


def run(args, work, env):
    return subprocess.run(args, cwd=work, env=env, capture_output=True, timeout=60)


def checked(result, code=0, diagnostic=None):
    if result.returncode != code or (
        diagnostic is not None and diagnostic not in result.stdout + result.stderr
    ):
        message = (result.stdout + result.stderr).decode(errors="replace")
        raise ValueError(f"{result.args} exited {result.returncode}: {message}")


def freeze(work, env):
    shutil.copyfile(HERE / "Selector.lean", work / "Selector.lean")
    checked(run(["lean", "-DwarningAsError=true", "-o", "Selector.olean", "Selector.lean"], work, env))
    for name in ("first", "renamed", "bitCase", "expected", "bitExpected"):
        result = run(["leanexport", "Selector", "--", f"Selector.{name}"], work, env)
        checked(result)
        (work / f"{name}.ndjson").write_bytes(result.stdout)

    # In the innermost application of the typed identity, expression 1 refers
    # to left : A and expression 7 to the more recent binder _right : B.
    good = (work / "first.ndjson").read_bytes()
    application = b'{"app":{"arg":1,"fn":8},"ie":9}'
    if good.count(application) != 1:
        raise ValueError("the expected selector application is absent or ambiguous")
    (work / "wrong.ndjson").write_bytes(good.replace(application, application.replace(b'"arg":1', b'"arg":7')))
    for name, digest in DIGESTS.items():
        data = (work / f"{name}.ndjson").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected export for {name}; use the official Lean 4.35.0 tools")


def compare(work, env):
    for case, theorem, target, declarations, status, reason in (
        ("first", "first", "expected", 1, "ACCEPT", "checked"),
        ("renamed", "renamed", "expected", 1, "ACCEPT", "checked"),
        ("wrong", "first", "expected", 0, "REJECT", "application-domain"),
        ("bitCase", "bitCase", "bitExpected", 2, "UNSUPPORTED", "symbolic-successor"),
    ):
        proof = f"{case}.ndjson"
        reference = run(["con-ron", proof], work, env)
        if declarations:
            checked(reference, 0, f"accepted {declarations} declarations".encode())
        else:
            checked(reference, 1, b"rejected: application type mismatch")
        if b"(--verified)" not in reference.stdout + reference.stderr:
            raise ValueError(f"{case}: con-ron did not report verification")
        product = run(["node", str(HERE / "check"), proof, f"Selector.{theorem}",
                       f"{target}.ndjson", f"Selector.{target}"], work, env)
        checked(product, {"ACCEPT": 0, "REJECT": 1, "UNSUPPORTED": 2}[status])
        verdict = json.loads(product.stdout)
        closure = [{"kind": "thm", "name": ["Selector", theorem]}] if status == "ACCEPT" else []
        if verdict != {"status": status, "reason": reason, "closure": closure, "assumptions": []}:
            raise ValueError(f"{case}: unexpected Eshkol verdict {verdict}")
        print(f"{case}: con-ron {'ACCEPT' if declarations else 'REJECT'}, Eshkol {status}/{reason}")


def main():
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        env = dict(os.environ, LEAN_PATH=str(work))
        freeze(work, env)
        compare(work, env)


if __name__ == "__main__":
    main()
