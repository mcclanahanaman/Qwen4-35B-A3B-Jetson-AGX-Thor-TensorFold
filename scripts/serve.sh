#!/usr/bin/env bash
# Start or stop the dual-shape Jetson AGX Thor Qwen4-35B-A3B server.
#
# Usage:
#   scripts/serve.sh start [--dflash2 | --mtp | --plain] [--exact | --mxfp8 | --rht4] [--vision] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
#
# Draft modes:
#   --dflash2  Use RadixArk/Qwen4-35B-A3B-Dflash2 drafter (default; FR-Spec 98K shortlist + shared_cap=3)
#   --mtp      Use the checkpoint's built-in MTP head (NVFP4/MXFP8 accelerated)
#   --plain    Disable speculative decoding (--no-drafts; Head2 + CUDA graph fast round on Thor)
#
# Target weight precision tiers (all 95% G-B dNLL CIs straddle zero):
#   --exact    100% unmodified BF16 dense + HC target weights (TF_THOR_DENSE_MXFP8=0 TF_THOR_HC_MXFP8=0, RHT4=0)
#   --mxfp8    Opt-in load-time OCP MXFP8 gs=32 dense + HC + W4A4 prefill (default; G-B dNLL +0.00637 vs BF16, CI [-0.0024, +0.0151])
#   --rht4     Experimental opt-in Block-64 RHT-NVFP4 on linear_attn + shared_expert + decoder HC (10L self_attn stays MXFP8;
#              -691.2 MB/step; G-B dNLL +0.00433 vs MXFP8, CI [-0.0101, +0.0187]; +0.01008 vs BF16, CI [-0.0041, +0.0242])
#
# Optional native media libraries for --vision (place in ./lib/ to auto-load via LD_LIBRARY_PATH):
#   lib/libtfvideo.so         FFmpeg 9.0.2 + Blackwell NVDEC (*_cuvid) + 12-thread ARM NEON video decode
#   lib/libturbojpeg.so.0     libjpeg-turbo 3.1.4.1 (ARM NEON; pinned CPU JPEG decode for --exact)
#   lib/libwebpdecoder.so.3   libwebp 1.6.0 (WebP image decode)
#   (System CUDA 13.2 libnvjpeg.so.13 is loaded dynamically at runtime for hardware nvJPEG in --mxfp8/--rht4.)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HERE/models}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-5}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
PIDFILE="$HERE/serve.pid"
LOG="$HERE/serve.log"
BIN="$HERE/bin/tensorfold-native"

if [ "${1:-}" = stop ]; then
  if [ -f "$PIDFILE" ]; then
    p=$(cat "$PIDFILE")
    kill "$p" 2>/dev/null || true
    while kill -0 "$p" 2>/dev/null; do sleep 0.5; done
    rm -f "$PIDFILE"
  fi
  echo stopped
  exit 0
fi

[ "${1:-}" = start ] || { sed -n '2,24p' "$0"; exit 1; }
shift

DRAFT_MODE=dflash2
PRECISION_MODE=mxfp8
VISION=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dflash2) DRAFT_MODE=dflash2; shift ;;
    --mtp)     DRAFT_MODE=mtp; shift ;;
    --plain)   DRAFT_MODE=plain; shift ;;
    --exact)   PRECISION_MODE=exact; shift ;;
    --mxfp8)   PRECISION_MODE=mxfp8; shift ;;
    --rht4)    PRECISION_MODE=rht4; shift ;;
    --vision)  VISION=1; shift ;;
    *)         EXTRA+=("$1"); shift ;;
  esac
done

[ -x "$BIN" ] || { echo "no $BIN: build with scripts/build.sh first"; exit 1; }
[ -f "$MODELS/Qwen4-35B-A3B-NVFP4/config.json" ] || { echo "missing $MODELS/Qwen4-35B-A3B-NVFP4"; exit 1; }
if [ "$DRAFT_MODE" = dflash2 ] && [ ! -f "$MODELS/Qwen4-35B-A3B-Dflash2/config.json" ]; then
  echo "missing $MODELS/Qwen4-35B-A3B-Dflash2 (download RadixArk/Qwen4-35B-A3B-Dflash2 or pass --mtp)"
  exit 1
fi

if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is already in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi

export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-9}"
export TF_FLASHNEXT_KV_PAGES="${TF_FLASHNEXT_KV_PAGES:-512}"
export TF_FLASHNEXT_FUSED_SPLIT="${TF_FLASHNEXT_FUSED_SPLIT:-1}"
export TF_FLASHNEXT_GRAPH_TAIL="${TF_FLASHNEXT_GRAPH_TAIL:-1}"
export TF_FLASHNEXT_TABLE_WARM="${TF_FLASHNEXT_TABLE_WARM:-0}"
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-16384}"
export TF_THOR_HEAD2_TOPK_BITS="${TF_THOR_HEAD2_TOPK_BITS:-6}"
export TF_THOR_MTP_NVFP4="${TF_THOR_MTP_NVFP4:-1}"
export TF_THOR_MTP_MXFP8="${TF_THOR_MTP_MXFP8:-1}"
case "$PRECISION_MODE" in
  exact)
    export TF_THOR_DENSE_MXFP8=0
    export TF_THOR_HC_MXFP8=0
    export TF_THOR_DENSE_RHT4=0
    export TF_THOR_HC_RHT4=0
    ;;
  rht4)
    export TF_THOR_DENSE_MXFP8=1
    export TF_THOR_HC_MXFP8=1
    export TF_THOR_DENSE_RHT4=1
    export TF_THOR_HC_RHT4=1
    ;;
  *)
    export TF_THOR_DENSE_MXFP8=1
    export TF_THOR_HC_MXFP8=1
    export TF_THOR_DENSE_RHT4=0
    export TF_THOR_HC_RHT4=0
    ;;
esac
if [ -d "$HERE/lib" ]; then
  export LD_LIBRARY_PATH="$HERE/lib:${LD_LIBRARY_PATH:-}"
fi

ARGS=(serve "$MODELS/Qwen4-35B-A3B-NVFP4" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
      --context "$CONTEXT" --parallel "$PARALLEL" --prompt-cache-gib "$PROMPT_CACHE_GIB" --no-update-check)
case "$DRAFT_MODE" in
  dflash2) ARGS+=(--drafter "$MODELS/Qwen4-35B-A3B-Dflash2") ;;
  plain)   ARGS+=(--no-drafts) ;;
esac
if [ "$VISION" -eq 1 ]; then
  ARGS+=(--vision --vision-max-images 16 --vision-image-tokens 16384 --vision-video-tokens 16384)
fi

setsid "$BIN" "${ARGS[@]}" "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
p=$(cat "$PIDFILE")
for _ in $(seq 1 300); do
  if curl -fsS "http://$HOST:$PORT/v1/models" > /dev/null 2>&1; then
    echo "serving ($DRAFT_MODE, $PRECISION_MODE, ctx=$CONTEXT, parallel=$PARALLEL, cache=${PROMPT_CACHE_GIB}G) on http://$HOST:$PORT/v1 (log: $LOG)"
    exit 0
  fi
  kill -0 "$p" 2>/dev/null || { echo "server exited:"; tail -25 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
echo "server did not come up in 300 s; see $LOG"
exit 1
