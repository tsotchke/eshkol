#!/usr/bin/env python3
"""Fail-closed verifier for the v1.4 TensorCore/Moonlab release contract."""
import argparse, hashlib, json, pathlib, subprocess, sys, xml.etree.ElementTree as ET

OLD_MOONLAB_SHA = "4bf83a6c47e7f1c53db14fcb2a61053499fd82df"
REQUIRED = {
    "tensorcore_adapter_test",
    "tensorcore_codegen_test",
    "tensorcore_compatibility_test",
    "tensorcore_language_aot_smoke",
    "zx_moonlab_crosscheck",
    "qaoa_moonlab_crosscheck",
}

def fail(message):
    raise SystemExit("release capability verification failed: " + message)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def cache_values(path):
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        if ":" in line and "=" in line:
            key, value = line.split("=", 1)[0].split(":", 1)[0], line.split("=", 1)[1]
            out[key] = value
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--junit", required=True)
    ap.add_argument("--package-dir")
    ap.add_argument("--platform", required=True)
    ap.add_argument("--arch", required=True)
    args = ap.parse_args()
    build = pathlib.Path(args.build_dir)
    cache = cache_values(build / "CMakeCache.txt")
    for key in ("ESHKOL_TENSORCORE_ENABLED", "ESHKOL_QUANTUM_ENABLED"):
        if cache.get(key) != "ON":
            fail(f"{key} is not ON")
    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    entry = manifest.get("entries", {}).get(f"{args.platform}-{args.arch}")
    if not isinstance(entry, dict):
        fail(f"manifest has no exact platform entry {args.platform}-{args.arch}")
    moon = {"git_sha": entry.get("moonlab_sha"), "source_dir": entry.get("moonlab_source"), "version": entry.get("moonlab_version"), "qsim_enable_tensorcore": entry.get("qsim_enable_tensorcore")}
    tc = entry
    moon_sha = moon.get("git_sha", "")
    if len(moon_sha) != 40 or moon_sha == OLD_MOONLAB_SHA:
        fail("Moonlab SHA is missing or is the unapproved old hardcoded SHA")
    source = pathlib.Path(moon.get("source_dir", ""))
    if not source.is_dir():
        fail("Moonlab producer source_dir is missing")
    actual_sha = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual_sha != moon_sha:
        fail(f"Moonlab producer SHA mismatch: manifest={moon_sha} actual={actual_sha}")
    if (source / "VERSION.txt").read_text().strip() != moon["version"]:
        fail("Moonlab VERSION.txt does not match manifest version")
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True)
    if dirty.strip():
        fail("Moonlab producer source has tracked or nonignored untracked changes")
    if not manifest.get("producer_rc") or not moon.get("version"):
        fail("Moonlab producer_rc/version are required")
    if moon.get("qsim_enable_tensorcore"):
        if cache.get("QSIM_ENABLE_TENSORCORE") != "ON":
            fail("producer manifest requires QSIM_ENABLE_TENSORCORE=ON but cache disagrees")
    tc_lib = pathlib.Path(tc.get("tensorcore_library", ""))
    if not tc_lib.is_file() or not tc.get("tensorcore_library_sha256") or sha256(tc_lib) != tc["tensorcore_library_sha256"]:
        fail("TensorCore installed library is missing or hash does not match manifest")
    hashes = {"tensorcore_runtime": "tensorcore_runtime_sha256", "tensorcore_package_manifest": "tensorcore_package_sha256", "tensorcore_capabilities_header": "tensorcore_capabilities_header_sha256"}
    for field, hash_field in hashes.items():
        p = pathlib.Path(tc.get(field, "")); h = tc.get(hash_field)
        if not p.is_file() or not h or sha256(p) != h:
            fail(f"TensorCore {field} is missing or hash does not match manifest")
    if str(cache.get("FETCHCONTENT_SOURCE_DIR_MOONLAB", "")).rstrip("/") != str(source):
        fail("CMake did not select the manifest Moonlab source")
    config_headers = list(build.glob("**/generated/eshkol/build_config.h"))
    if not config_headers:
        fail("generated build_config.h is missing")
    config_text = config_headers[0].read_text()
    if str(tc_lib) not in config_text:
        fail("CMake did not select the manifest TensorCore library")
    try:
        tests = json.loads(subprocess.check_output(["ctest", "--test-dir", str(build), "--show-only=json-v1"], text=True))["tests"]
    except (subprocess.CalledProcessError, KeyError, json.JSONDecodeError) as exc:
        fail(f"cannot read exact CTest inventory: {exc}")
    names = {t["name"] for t in tests}
    if not REQUIRED.issubset(names):
        fail(f"required capability CTest names missing: {sorted(REQUIRED - names)}")
    root = ET.parse(args.junit).getroot()
    all_cases = root.findall(".//testcase")
    if len({case.get("name") for case in all_cases}) != len(all_cases):
        fail("JUnit contains duplicate testcase names")
    cases = {case.get("name"): case for case in all_cases}
    if set(cases) != REQUIRED:
        fail(f"JUnit names mismatch: {sorted(cases)}")
    for name, case in cases.items():
        if case.get("status") in ("notrun", "disabled") or case.find("skipped") is not None or case.find("failure") is not None or case.find("error") is not None:
            fail(f"JUnit reports skipped/failed test: {name}")
    if args.package_dir:
        package = pathlib.Path(args.package_dir)
        marker = package / "share/eshkol/release-capabilities.json"
        if not marker.is_file():
            fail("shipping package lacks capability provenance marker")
        marker_data = json.loads(marker.read_text())
        if marker_data.get("tensorcore_enabled") is not True or marker_data.get("quantum_enabled") is not True:
            fail("shipping package marker is feature-off or malformed")
        for field in ("tensorcore_runtime", "moonlab_runtime"):
            p = package / marker_data.get(field, "")
            if not p.is_file() or sha256(p) != marker_data.get(field + "_sha256"):
                fail(f"shipping package provider {field} is missing or hash-mismatched")
    print("PASS: exact enabled-provider inventory, JUnit execution, provenance, and artifacts")

if __name__ == "__main__":
    main()
