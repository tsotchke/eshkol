#!/usr/bin/env bash
# Fetch and SHA-256 verify the pinned OpenXLA PJRT CPU plugin (v0.117.2)
# for live single-device and multi-device single-host XLA execution probes.
set -euo pipefail

if [ -n "${ESHKOL_PJRT_PLUGIN_PATH:-}" ] && [ -f "$ESHKOL_PJRT_PLUGIN_PATH" ]; then
    printf '%s\n' "$ESHKOL_PJRT_PLUGIN_PATH"
    exit 0
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
VERSION="v0.117.2"
PLUGIN_NAME="pjrt_c_api_cpu_${VERSION}_plugin.so"

case "${OS}:${ARCH}" in
    Linux:x86_64)
        ASSET="pjrt_cpu_linux_amd64.tar.gz"
        EXPECTED_SHA="5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a"
        ;;
    Darwin:arm64)
        ASSET="pjrt_cpu_darwin_arm64.tar.gz"
        EXPECTED_SHA="e0463c8be6d0ef55e6f15c910342616314f1a716602e8b2e4b5ac34a08e1f098"
        ;;
    *)
        echo "unsupported host for pinned PJRT CPU plugin: ${OS}:${ARCH}" >&2
        exit 1
        ;;
esac

CACHE_DIR="${ESHKOL_PJRT_CACHE_DIR:-${HOME}/.cache/eshkol/pjrt-cpu-${VERSION}}"
mkdir -p "$CACHE_DIR"
PLUGIN_PATH="$CACHE_DIR/$PLUGIN_NAME"
TARBALL="$CACHE_DIR/$ASSET"

if [ ! -f "$PLUGIN_PATH" ]; then
    URL="https://github.com/gomlx/pjrt-cpu-binaries/releases/download/${VERSION}/${ASSET}"
    TMP_TAR="${TARBALL}.tmp.$$"
    curl -fsSL "$URL" -o "$TMP_TAR"
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL_SHA="$(sha256sum "$TMP_TAR" | awk '{print $1}')"
    else
        ACTUAL_SHA="$(shasum -a 256 "$TMP_TAR" | awk '{print $1}')"
    fi
    if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
        rm -f -- "${TMP_TAR}"
        echo "SHA-256 mismatch for $ASSET: got $ACTUAL_SHA, expected $EXPECTED_SHA" >&2
        exit 1
    fi
    mv "$TMP_TAR" "$TARBALL"
    tar -xzf "$TARBALL" -C "$CACHE_DIR"
fi

if [ ! -f "$PLUGIN_PATH" ]; then
    echo "PJRT CPU plugin missing after extraction: $PLUGIN_PATH" >&2
    exit 1
fi
printf '%s\n' "$PLUGIN_PATH"
