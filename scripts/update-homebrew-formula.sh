#!/usr/bin/env bash
# update-homebrew-formula.sh
#
# Updates packaging/homebrew/eshkol.rb (and optionally the tsotchke/homebrew-eshkol
# tap repository) to point at the prebuilt release SDK tarballs for a new tag,
# using the published SHA256SUMS.txt asset from GitHub Releases.
#
# Usage:
#   scripts/update-homebrew-formula.sh <tag> [--push-tap]
#
# Examples:
#   scripts/update-homebrew-formula.sh v1.4.0-connection
#   scripts/update-homebrew-formula.sh v1.4.1 --push-tap

set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 <tag> [--push-tap]" >&2
    exit 1
fi

TAG="$1"
PUSH_TAP="${2:-}"
VERSION="$(printf '%s' "$TAG" | sed -E 's/^v([0-9]+\.[0-9]+\.[0-9]+).*/\1/')"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FORMULA_PATH="$REPO_ROOT/packaging/homebrew/eshkol.rb"
SUMS_URL="https://github.com/tsotchke/eshkol/releases/download/${TAG}/SHA256SUMS.txt"

if [ ! -f "$FORMULA_PATH" ]; then
    echo "error: formula not found at $FORMULA_PATH" >&2
    exit 1
fi

TMPDIR_DL="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_DL"' EXIT
SUMS_FILE="$TMPDIR_DL/SHA256SUMS.txt"

echo "==> Fetching $SUMS_URL ..."
attempt=0
max_attempts=10
while [ $attempt -lt $max_attempts ]; do
    if curl --fail --silent --location --output "$SUMS_FILE" "$SUMS_URL"; then
        break
    fi
    attempt=$((attempt + 1))
    echo "    attempt $attempt/$max_attempts failed, retrying in 5s..." >&2
    sleep 5
done

if [ ! -s "$SUMS_FILE" ]; then
    echo "error: failed to download $SUMS_URL after $max_attempts attempts" >&2
    exit 1
fi

python3 - "$FORMULA_PATH" "$TAG" "$VERSION" "$SUMS_FILE" <<'PY'
import re
import sys

formula_path, tag, version, sums_path = sys.argv[1:]
checksums = {}
with open(sums_path, encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            checksums[parts[1].lstrip("*")] = parts[0]

targets = [
    "macos-arm64-lite",
    "macos-x64-lite",
    "linux-arm64-lite",
    "linux-x64-lite",
]
resolved = {}
for target in targets:
    asset = f"eshkol-{tag}-{target}.tar.gz"
    if asset not in checksums:
        raise SystemExit(f"error: {asset} missing from SHA256SUMS.txt")
    resolved[target] = (
        f"https://github.com/tsotchke/eshkol/releases/download/{tag}/{asset}",
        checksums[asset],
    )

with open(formula_path, encoding="utf-8") as f:
    src = f.read()

src = re.sub(r'(?m)^  version "[^"]+"', f'  version "{version}"', src)
for target, (url, sha) in resolved.items():
    pat = re.compile(
        r'(url\s+"https://github\.com/tsotchke/eshkol/releases/download/[^"]+-'
        + re.escape(target)
        + r'\.tar\.gz"\n\s+sha256\s+)"[0-9a-f]+"'
    )
    new_src, n = pat.subn(lambda m: f'url "{url}"\n      sha256 "{sha}"', src)
    if n != 1:
        raise SystemExit(f"error: expected 1 {target} block in {formula_path}, matched {n}")
    src = new_src

with open(formula_path, "w", encoding="utf-8") as f:
    f.write(src)
print(f"==> updated {formula_path} for {tag} (version {version})")
PY

if [ "$PUSH_TAP" = "--push-tap" ]; then
    TAP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMPDIR_DL" "$TAP_DIR"' EXIT
    echo "==> Cloning tsotchke/homebrew-eshkol into $TAP_DIR"
    git clone --quiet --depth 1 git@github.com:tsotchke/homebrew-eshkol.git "$TAP_DIR/tap"
    cp "$FORMULA_PATH" "$TAP_DIR/tap/Formula/eshkol.rb"
    cd "$TAP_DIR/tap"
    if git diff --quiet; then
        echo "==> tap formula already up to date, nothing to push"
    else
        git add Formula/eshkol.rb
        git commit -m "eshkol: update prebuilt binary formula to ${TAG}"
        git push origin HEAD
        echo "==> pushed updated formula to tsotchke/homebrew-eshkol"
    fi
fi

echo "==> done"
