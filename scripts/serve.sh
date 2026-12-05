#!/usr/bin/env bash
# Start or stop the dual-shape Jetson AGX Thor Qwen4-35B-A3B server.
#
# Usage:
#   scripts/serve.sh start [--dflash2 | --mtp | --plain] [--exact | --mxfp8] [--vision] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
#
# Modes:
#   --dflash2  Use RadixArk/Qwen4-35B-A3B-Dflash2 drafter (default)
#   --mtp      Use the checkpoint's built-in MTP head (NVFP4/MXFP8 accelerated)
#   --plain    Disable speculative decoding (--no-drafts)
#
# Target weight precision:
#   --exact    100% unmodified BF16 dense + HC target weights (TF_THOR_DENSE_MXFP8=0 TF_THOR_HC_MXFP8=0)
#   --mxfp8    Opt-in load-time OCP MXFP8 gs=32 dense + HC (default; G-B dNLL +0.00499, 95% CI [-0.0044, +0.0133])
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

[ "${1:-}" = start ] || { sed -n '2,18p' "$0"; exit 1; }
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
if [ "$PRECISION_MODE" = exact ]; then
  export TF_THOR_DENSE_MXFP8=0
  export TF_THOR_HC_MXFP8=0
else
  export TF_THOR_DENSE_MXFP8=1
  export TF_THOR_HC_MXFP8=1
fi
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
  ARGS+=(--vision --vision-max-images 16 --vision-image-tokens 16384)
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
