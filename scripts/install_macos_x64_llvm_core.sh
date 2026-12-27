#!/usr/bin/env bash
# Build and install a minimal core-only LLVM 21.1.8 SDK for macOS x86_64.
#
# Homebrew dropped x86_64 macOS bottles for llvm@21, causing `brew install
# llvm@21` on macos-15-intel to compile clang, lld, lldb, mlir, polly, bolt,
# all 5 runtimes, and all 20+ targets from source (~5h24m, exceeding GitHub
# Actions' 6h hard job limit). Eshkol only needs core LLVM (X86, AArch64,
# WebAssembly) + libLLVM.dylib + llvm-config/llvm-dis/llc/opt, which builds
# in ~15-25 minutes on a cold cache and restores in seconds once cached.
set -euxo pipefail

LLVM_VERSION="${ESHKOL_MACOS_X64_LLVM_VERSION:-21.1.8}"
INSTALL_PREFIX="${ESHKOL_MACOS_X64_LLVM_PREFIX:-/usr/local/opt/eshkol-llvm@21}"

if [[ -x "$INSTALL_PREFIX/bin/llvm-config" && -x "$INSTALL_PREFIX/bin/llvm-dis" && -f "$INSTALL_PREFIX/lib/libLLVM.dylib" && -f "$INSTALL_PREFIX/LICENSE.TXT" ]]; then
  CACHED_VER="$("$INSTALL_PREFIX/bin/llvm-config" --version 2>/dev/null || true)"
  if [[ "$CACHED_VER" == "$LLVM_VERSION" ]]; then
    echo "Using cached macOS x64 core LLVM $CACHED_VER at $INSTALL_PREFIX"
    exit 0
  fi
  echo "Cached macOS x64 LLVM version mismatch ($CACHED_VER != $LLVM_VERSION); rebuilding."
fi

ZSTD_PREFIX="$(brew --prefix zstd)"
WORK_DIR="${RUNNER_TEMP:-/tmp}/eshkol-llvm-core-${LLVM_VERSION}"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT

TARBALL="$WORK_DIR/llvm-project-${LLVM_VERSION}.src.tar.xz"
URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/llvm-project-${LLVM_VERSION}.src.tar.xz"

echo "Downloading $URL"
curl --fail --location --connect-timeout 30 --speed-limit 102400 --speed-time 60 \
  --retry 5 --retry-delay 5 --retry-all-errors \
  --output "$TARBALL" "$URL"

# Extract only core LLVM, CMake modules, and third-party (no clang/lldb/mlir/polly/bolt).
tar -xJf "$TARBALL" -C "$WORK_DIR" \
  "llvm-project-${LLVM_VERSION}.src/llvm" \
  "llvm-project-${LLVM_VERSION}.src/cmake" \
  "llvm-project-${LLVM_VERSION}.src/third-party"

SRC_DIR="$WORK_DIR/llvm-project-${LLVM_VERSION}.src/llvm"
BUILD_DIR="$WORK_DIR/build"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 3)"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DLLVM_TARGETS_TO_BUILD="X86;AArch64;WebAssembly" \
  -DLLVM_PARALLEL_LINK_JOBS=1 \
  -DLLVM_BUILD_LLVM_DYLIB=ON \
  -DLLVM_LINK_LLVM_DYLIB=ON \
  -DLLVM_ENABLE_ZSTD=FORCE_ON \
  -Dzstd_INCLUDE_DIR="$ZSTD_PREFIX/include" \
  -Dzstd_LIBRARY="$ZSTD_PREFIX/lib/libzstd.dylib" \
  -DLLVM_ENABLE_ZLIB=ON \
  -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF \
  -DLLVM_ENABLE_LIBEDIT=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF \
  -DLLVM_ENABLE_OCAMLDOC=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_DOCS=OFF \
  -DLLVM_INCLUDE_UTILS=OFF \
  -DLLVM_TOOL_BUGPOINT_BUILD=OFF \
  -DLLVM_TOOL_BUGPOINT_PASSES_BUILD=OFF \
  -DLLVM_TOOL_DSYMUTIL_BUILD=OFF \
  -DLLVM_TOOL_LTO_BUILD=OFF \
  -DLLVM_TOOL_LLVM_LTO_BUILD=OFF \
  -DLLVM_TOOL_LLVM_LTO2_BUILD=OFF \
  -DLLVM_TOOL_OPT_VIEWER_BUILD=OFF

cmake --build "$BUILD_DIR" --parallel "$NCPU"
rm -rf "$INSTALL_PREFIX"
cmake --install "$BUILD_DIR"
cp -f "$SRC_DIR/LICENSE.TXT" "$INSTALL_PREFIX/LICENSE.TXT"

test -x "$INSTALL_PREFIX/bin/llvm-config"
test -x "$INSTALL_PREFIX/bin/llvm-dis"
test -f "$INSTALL_PREFIX/lib/libLLVM.dylib"
test -f "$INSTALL_PREFIX/LICENSE.TXT"
echo "Installed core LLVM $("$INSTALL_PREFIX/bin/llvm-config" --version) to $INSTALL_PREFIX"
otool -L "$INSTALL_PREFIX/lib/libLLVM.dylib"
