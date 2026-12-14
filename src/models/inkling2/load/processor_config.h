#pragma once

// The load-time cross-check of the stored `processor_config.json` against the bound `VisionConfig`
// and the compiled pixel pipeline (M5 item B, inkling2-vision-plan.md).
//
// This lives in ninfer_model_loading, beside plan_load, rather than in the family frontend: the
// shared loading library validates the artifact it loads, and a frontend dependency made the
// shared library link the whole Inkling 2 frontend (and its private FFmpeg edge). The check needs
// only pure host math - the placeholder string prompt_layout.cpp expands and the tile size
// processor.h computes - both inline constants of those headers, no frontend symbol.

#include "models/inkling2/config.h"

#include <stdexcept>
#include <string_view>

namespace ninfer::models::inkling2::loading {

// Cross-check the stored `processor_config.json` bytes of the processor resource against the bound
// `VisionConfig` and the compiled pixel pipeline (the Qwen front end's validate_pixel_pipeline is
// the precedent). Everything is refused with a named std::invalid_argument: malformed JSON, an
// unread member at either level, a pipeline flag not enabled, mean/std/rescale other than the
// 0.5 / 0.5 / 1/255 that fuse into the compiled RN32((v - 127.5) / 127.5) fast path, a `size`
// that is not the single tile of `merge_size * patch_size` pixels, an emitted patch/merge/temporal
// member that disagrees with the `VisionConfig`, and an `image_token` that is not the placeholder
// prompt_layout.cpp expands. Returns nothing: the bytes stay stored, the result is the refusal.
void check_processor_config(std::string_view processor_config_json, const VisionConfig& vision);

} // namespace ninfer::models::inkling2::loading
