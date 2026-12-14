#!/bin/bash
# capy-flash: the small Inkling 2 Mini test artifact with the Vision tower, for the engine
# integration tests that carry images (NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT:
# ninfer_inkling2_vision_session_test; the encoder test keeps the real tower artifact).
#
#   tools/capy_flash/make_test_inkling2_artifact.sh <Inkling 2 Mini checkpoint dir> <out dir>
#
# 1. tools/ref_ink/synthetic.py (CPU only, needs Python with torch and transformers): the small
#    synthetic checkpoint in the original format, always written with its image tower at the
#    registered head geometry (16 heads of head_dim 64, two layers, posemb grid 8, the projector
#    to the synthetic text width); tokenizer, template and processor_config.json are copied from
#    the source. Seed 1234.
# 2. tools.convert --recipe inkling2_mini --components text,vision: experts in their stored
#    NVFP4/MXFP8 words, the dense weights and the tower BF16 as stored, and the Vision component's
#    resources with processor_config.json (tools/convert/inkling2.py).
# Prints the export lines for the tests.
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,15p "$0"; exit 2; }
SRC=$1; OUT=$2; PY=${PYTHON:-python3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAME=inkling2-synth-vision
mkdir -p "$OUT"
[ -f "$OUT/$NAME/model.safetensors.index.json" ] ||
  "$PY" -B "$ROOT/tools/ref_ink/synthetic.py" --source "$SRC" --out "$OUT/$NAME" --seed 1234
(cd "$ROOT" && "$PY" -B -m tools.convert --model "$OUT/$NAME" --recipe inkling2_mini \
   --components text,vision --device cpu --name "capy-flash-$NAME" --out "$OUT/$NAME.ninfer")
# The text-path tests read the reference ids as tokens.txt beside the artifact.
cp "$OUT/$NAME/tokens.txt" "$OUT/tokens.txt"
echo "export NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT=$OUT/$NAME.ninfer"
