#!/usr/bin/env bash
# Inkling 2 Mini launcher: capy-serve-inkling2-mini.sh [artifact] [server flags...]
# Two 16 GB sm_120 boards in tensor parallel (no P2P needed): text, and images with NINFER_VISION=1,
# one request at a time (more requests queue), 253,952-token context. Environment overrides, as in
# the other launchers:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1)
#   NINFER_VISION=1 turns images on; the last --vision/--no-vision flag wins. When no artifact is
#   given the launcher chooses the installed model under NINFER_INSTALL_DIR (default: the parent
#   of the release directory, or ~/capy-flash with NINFER_SERVE pointing to a source build).
#   The artifact must carry the `vision` component, and the tower's ~1 GiB per
#   board is taken from the context: unless NINFER_MAX_CONTEXT is set, the launcher then reserves
#   196608 tokens (163840 with LoopCD and both drafters). Images are capped at --max-vision-tokens
#   4096 (the model's ceiling) and refused past it, never resized.
#   NINFER_MAX_CONTEXT (253952; 229376 with LoopCD and both drafters, below)
#   NINFER_PREFILL_CHUNK (4096: prompt tokens per prefill block, a multiple of 128)
#   NINFER_MODEL_ID (inkling-2-mini: the `model` name requests must use)
#   NINFER_DRAFTER (auto): auto uses both of the artifact's drafters, with the one that proposes, or
#   none, chosen every round (--spec auto --draft-tokens 3); 1 or mtp the DSpark drafter alone
#   (--spec mtp --draft-tokens 3); dflash2 the DFlash2 drafter alone (--spec dflash2 --draft-tokens 3);
#   0 no drafter
#   NINFER_LOOPCD=1 turns LoopCD on (--loopcd adaptive: contrastive decoding against the looped
#   core's first pass, off by default), NINFER_LOOPCD_OMEGA its strength (--loopcd-omega, else
#   the server's default)
# A drafter leaves the text as it is without one and takes VRAM from the context. --spec auto needs an
# artifact with both drafters (tools.convert --components text,mtp,dflash2, the published one): when the
# artifact declares no dflash2 component the launcher passes --spec mtp instead and says so, and an
# artifact without the selected drafter (--components text) starts and decodes without it. `--spec`
# or `--draft-tokens` after the artifact wins. --spec auto decodes faster than the DSpark drafter
# alone on prose, code and long writing; on answers about long documents it can stay a few per cent
# below the better of the two drafters (NINFER_DRAFTER=1 keeps DSpark alone).
# The context and the prefill blocks are reserved at startup, with the token embedding in pinned host
# memory (--embedding-host: one 0.9 GB copy in RAM that both boards read in place, identical results):
# 253,952 tokens with 4096-token blocks leave about 130 MiB free per 16 GB board with both drafters,
# about 570 MiB with the DSpark drafter alone. A board that also drives a display needs a smaller
# NINFER_MAX_CONTEXT (229376 leaves about 570 MiB with both drafters). Smaller blocks (2048) prefill
# 6-13 % slower and reserve less.
# LoopCD decodes about 16 % slower with the DSpark drafter and takes 0.5 GiB more per board. Both
# drafters and LoopCD do not fit 253,952 tokens: unless NINFER_MAX_CONTEXT is set, the launcher then
# reserves 229,376 (about 70 MiB free per board). With the DSpark drafter alone and LoopCD, 253,952
# tokens leave about 30 MiB (229,376 about 500 MiB).
# One device in NINFER_DEVICES runs at tp 1, which needs a 32 GB board (the weights are 20 GB): this
# is not verified, and the launcher refuses a smaller board.
# Extra flags are appended and win over these. Run it under a supervisor that restarts on a
# non-zero exit: the server exits with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd -P "$(dirname "$0")" && pwd)
server=${NINFER_SERVE:-"$here/bin/ninfer-serve"}
install=$(dirname "$here")
if [ -n "${NINFER_SERVE:-}" ]; then install=$HOME/capy-flash; fi
install=${NINFER_INSTALL_DIR:-"$install"}
artifact=
if [ $# -gt 0 ] && [[ $1 != --* && $1 != -h ]]; then artifact=$1; shift; fi
if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
  echo "usage: $0 [artifact] [server flags...]"
  exit 0
fi

images_on=${NINFER_VISION:-0}
requested_limit=0
for arg in "$@"; do
  case $arg in
    --vision) images_on=1 ;;
    --no-vision) images_on=0 ;;
    --max-vision-tokens) requested_limit=1 ;;
  esac
done
if [ -z "$artifact" ]; then
  artifact=$install/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  if [ "$images_on" = 1 ]; then
    artifact=$install/models/inkling2-mini-vision/capy-flash-inkling2-mini-nvfp4-vision.ninfer
    if [ ! -f "$artifact" ]; then
      printf '%s: missing vision artifact %s\nBuild it from the capy-flash checkout:\n  python3 tools/capy_flash/add_vision_inkling.py --dir %q\n' \
        "$0" "$artifact" "$install" >&2
      exit 2
    fi
  fi
fi
printf '%s: using artifact %s\n' "$0" "$artifact" >&2
devices=${NINFER_DEVICES:-0,1}
case $devices in
  *,*) parallel=(--tp 2 --devices "$devices") ;;
  *)
    mib=$(nvidia-smi -i "$devices" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true)
    case $mib in ''|*[!0-9]*) mib='?' ;; esac
    if ! [ "$mib" -ge 30000 ] 2>/dev/null; then
      echo "$0: Inkling 2 Mini needs two 16 GB GPUs (NINFER_DEVICES=0,1) or one GPU with 32 GB;" \
        "device $devices: $mib MiB" >&2
      exit 2
    fi
    echo "$0: one GPU ($mib MiB): the one-board run of Inkling 2 Mini is not verified" >&2
    parallel=(--device "$devices") ;;
esac
# Whether the artifact declares a dflash2 component: 0 yes, 1 no, 2 not a readable NInfer v3 entry file
# (the server then says what is wrong). The entry file starts with 32 bytes, the magic NINFER\0\3, the
# length of the JSON directory that follows (u64, little-endian like the host) and the artifact id; a
# record of the directory's `components` holds config and optionally target, resources and proposal
# (docs/maintainer/artifact-container.md).
has_dflash2() {
  local magic bytes
  magic=$(od -An -tx1 -N8 "$1" 2>/dev/null | tr -d ' \n') || return 2
  [ "$magic" = 4e494e4645520003 ] || return 2
  bytes=$(od -An -tu8 -j8 -N8 "$1" | tr -d ' \n')
  case $bytes in '' | 0 | *[!0-9]*) return 2 ;; esac
  LC_ALL=C grep -azqE '"dflash2"[[:space:]]*:[[:space:]]*\{[[:space:]]*"(config|target|resources|proposal)"' \
    < <(head -c "$((32 + bytes))" "$1")
}
case ${NINFER_DRAFTER:-auto} in
  auto)
    found=0
    has_dflash2 "$artifact" || found=$?
    if [ "$found" = 1 ]; then
      echo "$0: $artifact has no dflash2 drafter;" \
        "using --spec mtp (the DSpark drafter) instead of --spec auto" >&2
      drafter=(--spec mtp --draft-tokens 3)
    else
      drafter=(--spec auto --draft-tokens 3)
    fi
    ;;
  1 | mtp) drafter=(--spec mtp --draft-tokens 3) ;;
  dflash2) drafter=(--spec dflash2 --draft-tokens 3) ;;
  0) drafter=() ;;
  *) echo "$0: NINFER_DRAFTER takes auto, 1, mtp, dflash2 or 0 (got ${NINFER_DRAFTER})" >&2; exit 2 ;;
esac
vision=()
if [ "$images_on" = 1 ]; then
  vision=(--vision)
fi
if [ "$images_on" = 1 ] && [ "$requested_limit" = 0 ]; then vision+=(--max-vision-tokens 4096); fi
# The tower, its encode workspace and the handoff take about 1 GiB (0.8 GiB with the DSpark
# drafter) from the context; these defaults leave the margins the text budgets target.
if [ "$images_on" = 1 ]; then
  context=${NINFER_MAX_CONTEXT:-196608}
else
  context=${NINFER_MAX_CONTEXT:-253952}
fi
loopcd=()
if [ "${NINFER_LOOPCD:-0}" = 1 ]; then
  loopcd=(--loopcd adaptive)
  if [ -n "${NINFER_LOOPCD_OMEGA:-}" ]; then loopcd+=(--loopcd-omega "$NINFER_LOOPCD_OMEGA"); fi
  if [ "${drafter[1]:-}" = auto ] && [ -z "${NINFER_MAX_CONTEXT:-}" ]; then
    if [ "$images_on" = 1 ]; then context=163840; else context=229376; fi
  fi
fi
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$server" "$artifact" "${parallel[@]}" "${drafter[@]}" "${vision[@]}" "${loopcd[@]}" \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --max-context "$context" --prefill-chunk "${NINFER_PREFILL_CHUNK:-4096}" --embedding-host \
  --model-id "${NINFER_MODEL_ID:-inkling-2-mini}" "$@"
