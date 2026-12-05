#!/usr/bin/env bash
# Build all optional native aarch64 media + structured-output libraries for Jetson AGX Thor into ./lib/:
#   - lib/libtfgrammar.so      (xgrammar structured outputs & strict tool-call JSON)
#   - lib/libtfvideo.so        (FFmpeg 9.0.2 static PIC + Blackwell NVDEC *_cuvid + 12-thread ARM NEON)
#   - lib/libturbojpeg.so.0    (libjpeg-turbo 3.1.4.1 ARM NEON; pinned CPU JPEG decode for --exact)
#   - lib/libwebpdecoder.so.3  (libwebp 1.6.0 WebP image decode)
#
# Requirements: Zig 0.17.0, git, curl, cmake, make, ninja (or make), pkg-config, nasm/yasm (if x86).
# Usage: scripts/build_media.sh [WORKDIR]   (default: ./build)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HERE/build}"
TF_DIR="$WORK/TensorFold"
ZIG="${ZIG:-zig}"
TARGET="${TARGET:-aarch64-linux-gnu.2.28}"
JOBS="${JOBS:-$(nproc)}"

[ -d "$TF_DIR/.git" ] || { echo "Run scripts/build.sh first so $TF_DIR exists"; exit 1; }
mkdir -p "$HERE/lib" "$WORK/media-src"

echo "=== [1/4] Building libtfgrammar.so (xgrammar) ==="
XGRAMMAR_DIR="$WORK/media-src/xgrammar"
if [ ! -d "$XGRAMMAR_DIR/.git" ]; then
  git clone --depth 1 --branch v0.1.27 --recurse-submodules https://github.com/mlc-ai/xgrammar.git "$XGRAMMAR_DIR"
fi
(
  cd "$TF_DIR"
  "$ZIG" build grammar -Dtarget="$TARGET" -Doptimize=fast -Dxgrammar="$XGRAMMAR_DIR" --prefix "$WORK/out-grammar"
)
cp -f "$WORK/out-grammar/native/lib/libtfgrammar.so" "$HERE/lib/libtfgrammar.so"

echo "=== [2/4] Building libtfvideo.so (FFmpeg 9.0.2 + Blackwell NVDEC n13.0.19.0) ==="
NV_HEADERS_DIR="$WORK/media-src/nv-codec-headers"
FFMPEG_PREFIX="$WORK/media-src/ffmpeg-nvdec-prefix"
if [ ! -d "$NV_HEADERS_DIR/.git" ]; then
  git clone --depth 1 --branch n13.0.19.0 https://github.com/FFmpeg/nv-codec-headers.git "$NV_HEADERS_DIR"
fi
make -C "$NV_HEADERS_DIR" install PREFIX="$FFMPEG_PREFIX" >/dev/null
if [ ! -f "$FFMPEG_PREFIX/lib/libavcodec.a" ]; then
  mkdir -p "$WORK/media-src/ffmpeg-src"
  cd "$WORK/media-src/ffmpeg-src"
  if [ ! -d "ffmpeg-9.0.2" ]; then
    [ -f "ffmpeg-9.0.2.tar.xz" ] || curl -sSfLO "https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz"
    echo "8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e  ffmpeg-9.0.2.tar.xz" | sha256sum -c -
    tar xf ffmpeg-9.0.2.tar.xz
  fi
  cd ffmpeg-9.0.2
  PKG_CONFIG_PATH="$FFMPEG_PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
  ./configure --prefix="$FFMPEG_PREFIX" --enable-static --disable-shared --enable-pic \
    --disable-programs --disable-doc --disable-network --disable-autodetect --disable-everything \
    --disable-avdevice --disable-avfilter --disable-swresample \
    --enable-avcodec --enable-avformat --enable-swscale \
    --enable-ffnvcodec --enable-cuvid \
    --enable-decoder=h264,hevc,vp8,vp9,mpeg4,h264_cuvid,hevc_cuvid,vp8_cuvid,vp9_cuvid,av1_cuvid \
    --enable-parser=h264,hevc,vp8,vp9,mpeg4video \
    --enable-demuxer=mov,matroska \
    --enable-bsf=vp9_superframe_split,h264_mp4toannexb,hevc_mp4toannexb
  make -j"$JOBS"
  make install
fi
(
  cd "$TF_DIR"
  "$ZIG" build video -Dtarget="$TARGET" -Doptimize=fast -Dffmpeg="$FFMPEG_PREFIX" --prefix "$WORK/out-video"
)
cp -f "$WORK/out-video/native/lib/libtfvideo.so" "$HERE/lib/libtfvideo.so"

echo "=== [3/4] Building libturbojpeg.so.0 (libjpeg-turbo 3.1.4.1 ARM NEON) ==="
TJ_DIR="$WORK/media-src/libjpeg-turbo-3.1.4.1"
if [ ! -f "$HERE/lib/libturbojpeg.so.0" ]; then
  cd "$WORK/media-src"
  if [ ! -d "$TJ_DIR" ]; then
    curl -sSfL "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" -o libjpeg-turbo-3.1.4.1.tar.gz
    tar xf libjpeg-turbo-3.1.4.1.tar.gz
  fi
  cmake -S "$TJ_DIR" -B "$WORK/media-src/tj-build" -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DWITH_JAVA=OFF
  cmake --build "$WORK/media-src/tj-build" --target turbojpeg -j"$JOBS"
  cp -L "$WORK/media-src/tj-build/libturbojpeg.so.0" "$HERE/lib/libturbojpeg.so.0"
fi

echo "=== [4/4] Building libwebpdecoder.so.3 (libwebp 1.6.0) ==="
WEBP_DIR="$WORK/media-src/libwebp-1.6.0"
if [ ! -f "$HERE/lib/libwebpdecoder.so.3" ]; then
  cd "$WORK/media-src"
  if [ ! -d "$WEBP_DIR" ]; then
    curl -sSfL "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" -o libwebp-1.6.0.tar.gz
    tar xf libwebp-1.6.0.tar.gz
  fi
  cmake -S "$WEBP_DIR" -B "$WORK/media-src/webp-build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
    -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF
  cmake --build "$WORK/media-src/webp-build" --target webpdecoder -j"$JOBS"
  cp -L "$WORK/media-src/webp-build/libwebpdecoder.so.3" "$HERE/lib/libwebpdecoder.so.3"
fi

echo "=== Native media + grammar libs ready in $HERE/lib/ ==="
ls -lh "$HERE/lib/"
sha256sum "$HERE/lib/"*.so*
