"""Offline checks for SDK archive selection, verification and upgrade rollback."""

import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
UNIX = ROOT / "site/static/install.sh"
WINDOWS = ROOT / "site/static/install.ps1"
PWSH = shutil.which("pwsh")
TAG = json.loads((ROOT / "tests/coverage/release_record.json").read_text())["tag"]
DOWNLOAD = "https://github.com/tsotchke/eshkol/releases/download"
POSIX = os.name == "posix" and shutil.which("sh") is not None


def executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def archive_name(tag, platform, arch, variant):
    extension = "zip" if platform == "windows" else "tar.gz"
    return f"eshkol-{tag}-{platform}-{arch}-{variant}.{extension}"


def supported(platform, arch, variant):
    return variant != "cuda" or platform == "linux" or (platform, arch) == ("windows", "x64")


class InstallerTests(unittest.TestCase):
    def setUp(self):
        durable = os.environ.get("ESHKOL_DURABLE_WORK_ROOT")
        parent = Path(durable).resolve() if durable else ROOT / ".scratch"
        parent.mkdir(parents=True, exist_ok=True)
        if durable:
            self.work = Path(tempfile.mkdtemp(dir=parent, prefix="sdk-installer-"))
        else:
            temporary = tempfile.TemporaryDirectory(dir=parent, prefix="sdk-installer-")
            self.addCleanup(temporary.cleanup)
            self.work = Path(temporary.name)
        self.prefix = self.work / "SDK with spaces"
        self.log = self.work / "compiler.log"
        self.assets = self.work / "mock release"
        self.assets.mkdir()
        self.tools = self.work / "tools"
        self.tools.mkdir()
        executable(self.tools / "uname", """#!/bin/sh
case "$1" in
    -s) echo "$MOCK_OS" ;;
    -m) echo "$MOCK_ARCH" ;;
    *) exit 2 ;;
esac
""")
        # Restrict the real curl transfer to the synthetic file:// release.
        executable(self.tools / "curl", """#!/bin/sh
set -eu
test "$#" = 4 && test "$1" = -fsSL && test "$3" = -o || exit 2
case "$2" in
    "$BASE/SHA256SUMS.txt") file=SHA256SUMS.txt ;;
    "$BASE/$ARCHIVE") file=$ARCHIVE ;;
    *) exit 2 ;;
esac
exec "$LOCAL_CURL" -q --proto '=file' -fsS "$ASSETS/$file" -o "$4"
""")
        self.launcher = self.work / "offline.ps1"
        self.launcher.write_text(r"""
param([string]$Version, [string]$Variant, [string]$Prefix, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
function Invoke-WebRequest {
    param([switch]$UseBasicParsing, [string]$Uri, [string]$OutFile)
    if ($Uri -ceq "$env:BASE/SHA256SUMS.txt") { $file = 'SHA256SUMS.txt' }
    elseif ($Uri -ceq "$env:BASE/$env:ARCHIVE") { $file = $env:ARCHIVE }
    else { throw "Unexpected URL $Uri" }
    [IO.File]::Copy(([uri]"$env:ASSETS/$file").LocalPath, $OutFile)
}
$env:OS = 'Windows_NT'
$before = $env:Path
& $env:INSTALLER -NoPath @PSBoundParameters
if ($env:Path -cne $before) { throw 'Unexpected PATH change' }
""", encoding="utf-8")

    def invoke(self, platform, arch, variant="lite", tag=TAG, dry=True):
        win = platform == "windows"
        env = dict(os.environ, HOME=str(self.work), USERPROFILE=str(self.work),
                   TMPDIR=str(self.work), TMP=str(self.work), TEMP=str(self.work),
                   POWERSHELL_TELEMETRY_OPTOUT="1", INSTALLER=str(WINDOWS),
                   COMPILER_LOG=str(self.log), ASSETS=self.assets.as_uri(),
                   BASE=f"{DOWNLOAD}/{tag}", ARCHIVE=archive_name(tag, platform, arch, variant))
        if win:
            env.update(PROCESSOR_ARCHITECTURE={"arm64": "ARM64", "x64": "AMD64"}[arch],
                       PROCESSOR_ARCHITEW6432="")
            cmd = [PWSH, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", self.launcher,
                   "-Version", tag, "-Variant", variant, "-Prefix", self.prefix]
            if dry:
                cmd.append("-DryRun")
        else:
            env.update(PATH=str(self.tools) + os.pathsep + os.environ["PATH"],
                       LOCAL_CURL=shutil.which("curl") or "",
                       MOCK_OS="Darwin" if platform == "macos" else "Linux",
                       MOCK_ARCH={"macos": {"arm64": "arm64", "x64": "x86_64"},
                                  "linux": {"arm64": "aarch64", "x64": "amd64"}}[platform][arch])
            cmd = ["sh", UNIX, "--version", tag, "--variant", variant,
                   "--prefix", self.prefix, "--no-path"]
            if dry:
                cmd.append("--dry-run")
        return subprocess.run(cmd, cwd=self.work, env=env, timeout=45, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def test_release_asset_set(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        assets = re.findall(r'"(eshkol-\$\{RELEASE_TAG\}-[^"]+\.(?:tar\.gz|zip))"', workflow)
        actual = [name.replace("$" + "{RELEASE_TAG}", TAG) for name in assets]
        expected = [archive_name(TAG, os_name, arch, variant)
                    for os_name, arch, variant in itertools.product(
                        ("linux", "macos", "windows"), ("x64", "arm64"), ("lite", "xla", "cuda"))
                    if supported(os_name, arch, variant)]
        self.assertEqual(len(actual), 15)
        self.assertCountEqual(actual, expected)

    def check_matrix(self, platform):
        for arch, variant in itertools.product(("x64", "arm64"), ("lite", "xla", "cuda")):
            with self.subTest(platform=platform, arch=arch, variant=variant):
                result = self.invoke(platform, arch, variant)
                self.assertFalse(self.prefix.exists(), result.stdout)
                if not supported(platform, arch, variant):
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("provide lite and xla", result.stdout)
                    continue
                self.assertEqual(result.returncode, 0, result.stdout)
                name = archive_name(TAG, platform, arch, variant)
                self.assertEqual(result.stdout.splitlines(), [
                    f"Archive: {name}", f"URL: {DOWNLOAD}/{TAG}/{name}",
                    f"Checksums: {DOWNLOAD}/{TAG}/SHA256SUMS.txt", f"Prefix: {self.prefix}"])

    @unittest.skipUnless(POSIX, "requires a POSIX shell")
    def test_unix_syntax_and_archives(self):
        subprocess.run(["sh", "-n", UNIX], check=True, timeout=15)
        self.check_matrix("linux")
        self.check_matrix("macos")

    @unittest.skipUnless(PWSH, "requires pwsh")
    def test_windows_archives(self):
        self.check_matrix("windows")

    def check_invalid_tags(self, platform):
        for tag in ("1.4.0", "v1..2", "v1/../other", "v1?query"):
            with self.subTest(tag=tag):
                result = self.invoke(platform, "x64", tag=tag)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertNotIn("Archive: ", result.stdout)
                self.assertFalse(self.prefix.exists())

    @unittest.skipUnless(POSIX, "requires a POSIX shell")
    def test_unix_rejects_invalid_tags(self):
        self.check_invalid_tags("linux")

    @unittest.skipUnless(PWSH, "requires pwsh")
    def test_windows_rejects_invalid_tags(self):
        self.check_invalid_tags("windows")

    def make_release(self, platform, tag, fault=None):
        name = archive_name(tag, platform, "x64", "lite")
        archive = self.assets / name
        sdk = self.work / name.removesuffix(".zip").removesuffix(".tar.gz")
        runner = sdk / "bin" / ("eshkol-run.exe" if platform == "windows" else "eshkol-run")
        stamp = sdk / "share/eshkol/release-tag"
        runner.parent.mkdir(parents=True)
        stamp.parent.mkdir(parents=True)
        stamp.write_text(tag + "\n", encoding="ascii")
        # The rollback control passes in staging, then fails at the final path.
        check = 'case "$0" in */.staging-*/*) ;; *) exit 41 ;; esac\n' if fault == "publish" else ""
        executable(runner, '#!/bin/sh\ntest "$1" = --version || exit 2\n'
                   'echo "$0" >> "$COMPILER_LOG"\n' + check + f'echo "Eshkol Compiler {tag}"\n')
        if platform == "windows":
            with zipfile.ZipFile(archive, "w") as bundle:
                for path in sdk.rglob("*"):
                    bundle.write(path, path.relative_to(self.work))
        else:
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(sdk, arcname=sdk.name)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if fault == "checksum":
            digest = "0" * 64
        (self.assets / "SHA256SUMS.txt").write_text(
            f"{digest}  {name}.bak\n{digest}  {name}\n", encoding="ascii")

    def check_upgrade(self, platform):
        self.prefix.mkdir()
        config = self.prefix / "config.toml"
        config.write_bytes(b"local settings")
        self.make_release(platform, TAG)
        first = self.invoke(platform, "x64", dry=False)
        self.assertEqual(first.returncode, 0, first.stdout)
        stamp = self.prefix / "share/eshkol/release-tag"
        self.assertEqual(stamp.read_text().strip(), TAG)

        def snapshot():
            return {p.relative_to(self.prefix): p.read_bytes()
                    for p in self.prefix.rglob("*") if p.is_file()}

        original = snapshot()
        for tag, fault in (("v2.0.0-test", "checksum"), ("v2.0.1-test", "publish"),
                           ("v2.0.2-test", None)):
            with self.subTest(tag=tag, fault=fault):
                self.make_release(platform, tag, fault)
                before = len(self.log.read_text().splitlines())
                result = self.invoke(platform, "x64", tag=tag, dry=False)
                calls = self.log.read_text().splitlines()[before:]
                self.assertFalse((self.prefix / ".eshkol-install-lock").exists())
                self.assertFalse(list(self.prefix.glob(".staging-*")))
                self.assertEqual(config.read_bytes(), b"local settings")
                if fault:
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(snapshot(), original)
                    if fault == "checksum":
                        self.assertIn("SHA-256 mismatch", result.stdout)
                        self.assertEqual(calls, [])
                    else:
                        self.assertEqual(len(calls), 2, result.stdout)
                        self.assertIn("/.staging-", calls[0])
                        self.assertEqual(Path(calls[1]).parent, self.prefix / "bin")
                else:
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(stamp.read_text().strip(), tag)
                    self.assertEqual([p.read_text().strip() for p in
                                      self.prefix.glob(".previous-*/share/eshkol/release-tag")], [TAG])

    @unittest.skipUnless(POSIX and shutil.which("curl"), "requires sh and curl")
    def test_unix_upgrade_and_rollback(self):
        self.check_upgrade("macos" if sys.platform == "darwin" else "linux")

    @unittest.skipUnless(POSIX and PWSH, "requires pwsh and a POSIX stand-in compiler")
    def test_powershell_upgrade_and_rollback(self):
        self.check_upgrade("windows")


if __name__ == "__main__":
    unittest.main()
