#!/usr/bin/env bash
# Build the dual-shape (80B + 35B) sm_110a TensorFold CUDA server from source:
# upstream TensorFold v1.3.8 (fb00ac31e) + this repository's 31 atomic patches (0001-0031).
#
# Requirements: Zig 0.17.0, CUDA 13.x (nvcc), git.
# Usage: scripts/build.sh [--with-media] [WORKDIR]   (default: ./build)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
WITH_MEDIA=0
WORK="$HERE/build"
for arg in "$@"; do
  case "$arg" in
    --with-media) WITH_MEDIA=1 ;;
    *) WORK="$arg" ;;
  esac
done

BASE=fb00ac31e
ZIG="${ZIG:-zig}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
SM="${SM:-110}"
TARGET="${TARGET:-aarch64-linux-gnu.2.28}"

"$ZIG" version | grep -q '^0\.17\.' || { echo "Zig 0.17.x is required (found: $("$ZIG" version))"; exit 1; }
[ -x "$NVCC" ] || { echo "nvcc not found at $NVCC (set NVCC=...)"; exit 1; }

if [ ! -d "$WORK/TensorFold/.git" ]; then
  mkdir -p "$WORK"
  git clone https://github.com/ashhart/TensorFold.git "$WORK/TensorFold"
fi

cd "$WORK/TensorFold"
if ! git log -1 --format=%s | grep -q 'EAQ-calibrated RHT-NVFP4 v2'; then
  git checkout -q "$BASE"
  git -c user.name=recipe -c user.email=recipe@localhost am "$HERE"/patches/*.patch
fi

"$ZIG" build native \
  -Dtarget="$TARGET" \
  -Doptimize=fast \
  -Dstrip=true \
  -Dnvcc="$NVCC" \
  -Dsm="$SM" \
  --prefix zig-out-thor

mkdir -p "$HERE/bin"
cp zig-out-thor/native/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
echo "built: $HERE/bin/tensorfold-native"
sha256sum "$HERE/bin/tensorfold-native"

if [ "$WITH_MEDIA" -eq 1 ]; then
  bash "$HERE/scripts/build_media.sh" "$WORK"
fi
