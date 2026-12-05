#!/usr/bin/env bash
# Package one turnkey, self-contained Jetson AGX Thor (sm_110a, aarch64) release tarball:
#   bin/tensorfold-native + lib/{libtfgrammar,libtfvideo,libturbojpeg,libwebpdecoder} + scripts/serve.sh + README.md
# Usage: scripts/package_release.sh [VERSION] [OUT_DIR]
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
VER="${1:-v0.4.0-thor-sm110a}"
OUT="${2:-$HERE/dist}"
PKG="tensorfold-qwen4-35b-${VER}"
STAGE="$OUT/$PKG"

[ -x "$HERE/bin/tensorfold-native" ] || { echo "Missing $HERE/bin/tensorfold-native (run scripts/build.sh first)"; exit 1; }
for so in libtfgrammar.so libtfvideo.so libturbojpeg.so.0 libwebpdecoder.so.3; do
  [ -f "$HERE/lib/$so" ] || { echo "Missing $HERE/lib/$so (run scripts/build_media.sh first)"; exit 1; }
done

rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/scripts"
cp -a "$HERE/bin/tensorfold-native" "$STAGE/bin/"
cp -a "$HERE/lib/libtfgrammar.so" "$HERE/lib/libtfvideo.so" "$HERE/lib/libturbojpeg.so.0" "$HERE/lib/libwebpdecoder.so.3" "$STAGE/lib/"
cp -a "$HERE/scripts/serve.sh" "$STAGE/scripts/"
cp -a "$HERE/README.md" "$HERE/LICENSE" "$STAGE/" 2>/dev/null || cp -a "$HERE/README.md" "$STAGE/"
chmod +x "$STAGE/bin/tensorfold-native" "$STAGE/scripts/serve.sh"

(
  cd "$STAGE"
  sha256sum bin/tensorfold-native lib/* scripts/serve.sh > SHA256SUMS
)
tar -C "$OUT" -czf "$OUT/${PKG}.tar.gz" "$PKG"
(
  cd "$OUT"
  sha256sum "${PKG}.tar.gz" > "${PKG}.tar.gz.sha256"
)
rm -rf "$STAGE"
ls -lh "$OUT/${PKG}.tar.gz"
cat "$OUT/${PKG}.tar.gz.sha256"
