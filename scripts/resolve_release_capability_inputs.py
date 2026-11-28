#!/usr/bin/env python3
"""Resolve only owner-approved, digest-pinned provider inputs for a package leg."""
import argparse, hashlib, json, pathlib, subprocess, sys

OLD_SHA = "4bf83a6c47e7f1c53db14fcb2a61053499fd82df"

def die(message):
    raise SystemExit("capability manifest rejected: " + message)

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--format", choices=("json", "github-env"), default="json")
    a = ap.parse_args()
    m = json.loads(pathlib.Path(a.manifest).read_text())
    if m.get("schema_version") != 1 or not m.get("producer_rc"):
        die("schema_version=1 and producer_rc are required")
    key = f"{a.platform}-{a.arch}"
    e = m.get("entries", {}).get(key)
    if not isinstance(e, dict):
        die(f"no approved entry for {key}")
    for field in ("tensorcore_dir", "tensorcore_library", "tensorcore_library_sha256", "tensorcore_runtime", "tensorcore_runtime_sha256", "tensorcore_package_manifest", "tensorcore_package_sha256", "tensorcore_capabilities_header", "tensorcore_capabilities_header_sha256", "tensorcore_resources", "moonlab_source", "moonlab_sha", "moonlab_version"):
        if not e.get(field):
            die(f"entry {key} lacks {field}")
    moon = e["moonlab_sha"]
    if len(moon) != 40 or moon == OLD_SHA:
        die("Moonlab SHA is missing or the unapproved old hardcoded SHA")
    tc_lib = pathlib.Path(e["tensorcore_library"])
    if not tc_lib.is_file() or digest(tc_lib) != e["tensorcore_library_sha256"]:
        die("TensorCore library is missing or has the wrong SHA-256")
    tc_runtime = pathlib.Path(e["tensorcore_runtime"])
    if not tc_runtime.is_file() or digest(tc_runtime) != e["tensorcore_runtime_sha256"]:
        die("TensorCore runtime library is missing or has the wrong SHA-256")
    tc_pkg = pathlib.Path(e["tensorcore_package_manifest"])
    if not tc_pkg.is_file() or digest(tc_pkg) != e["tensorcore_package_sha256"]:
        die("TensorCore package manifest is missing or has the wrong SHA-256")
    tc_header = pathlib.Path(e["tensorcore_capabilities_header"])
    if not tc_header.is_file() or digest(tc_header) != e["tensorcore_capabilities_header_sha256"]:
        die("TensorCore capabilities header is missing or has the wrong SHA-256")
    if not isinstance(e["tensorcore_resources"], dict) or not e["tensorcore_resources"]:
        die("TensorCore runtime resources (including metallib where required) are required")
    for resource, expected in e["tensorcore_resources"].items():
        resource_path = pathlib.Path(resource)
        if not resource_path.is_file() or digest(resource_path) != expected:
            die(f"TensorCore resource is missing or has the wrong SHA-256: {resource}")
    tc_dir = pathlib.Path(e["tensorcore_dir"])
    if not (tc_dir / "tensorcoreConfig.cmake").is_file():
        die("TensorCore CMake package config is missing")
    moon_src = pathlib.Path(e["moonlab_source"])
    if not moon_src.is_dir():
        die("Moonlab producer source is missing")
    actual = subprocess.check_output(["git", "-C", str(moon_src), "rev-parse", "HEAD"], text=True).strip()
    if actual != moon:
        die(f"Moonlab SHA mismatch: manifest={moon} actual={actual}")
    out = {
        "tensorcore_dir": str(tc_dir),
        "tensorcore_library": str(tc_lib),
        "tensorcore_runtime": str(tc_runtime),
        "tensorcore_runtime_sha256": e["tensorcore_runtime_sha256"],
        "tensorcore_package_manifest": str(tc_pkg),
        "tensorcore_package_sha256": e["tensorcore_package_sha256"],
        "tensorcore_capabilities_header": str(tc_header),
        "tensorcore_capabilities_header_sha256": e["tensorcore_capabilities_header_sha256"],
        "tensorcore_resources": e["tensorcore_resources"],
        "moonlab_source": str(moon_src),
        "moonlab_sha": moon,
        "moonlab_version": str(e["moonlab_version"]),
        "qsim_enable_tensorcore": bool(e.get("qsim_enable_tensorcore")),
        "producer_rc": str(m["producer_rc"]),
    }
    if a.format == "json":
        print(json.dumps(out, sort_keys=True))
    else:
        names = {
            "RELEASE_TENSORCORE_DIR": out["tensorcore_dir"],
            "RELEASE_TENSORCORE_LIBRARY": out["tensorcore_library"],
            "RELEASE_TENSORCORE_RUNTIME": out["tensorcore_runtime"],
            "RELEASE_TENSORCORE_RUNTIME_SHA256": out["tensorcore_runtime_sha256"],
            "RELEASE_TENSORCORE_PACKAGE_SHA256": out["tensorcore_package_sha256"],
            "RELEASE_TENSORCORE_HEADER_SHA256": out["tensorcore_capabilities_header_sha256"],
            "RELEASE_MOONLAB_SOURCE": out["moonlab_source"],
            "RELEASE_MOONLAB_SHA": out["moonlab_sha"],
            "RELEASE_MOONLAB_VERSION": out["moonlab_version"],
            "RELEASE_QSIM_ENABLE_TENSORCORE": "ON" if out["qsim_enable_tensorcore"] else "OFF",
            "RELEASE_PROVIDER_RC": out["producer_rc"],
        }
        for k, v in names.items():
            if "\n" in v or "\r" in v:
                die(f"{k} contains a newline")
            print(f"{k}={v}")

if __name__ == "__main__":
    main()
