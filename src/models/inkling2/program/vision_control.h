#pragma once

// The host control tables of the Inkling 2 Vision tower: everything a tower launch needs besides
// the patch payload, built on the host at admission from the prepared grids and the tower's config,
// and uploaded per chunk. They are the tensors the oracle derives on the fly from `image_grid_thw`
// (`modeling_inkling2.py:1677-1693` and the embeddings at `:1330-1337`), so the builder is
// byte-exact against the M0 goldens `tests/fixtures/inkling2_vision/*_tables.npz`, which record
// those tensors.
//
// One image is one attention segment of `1 + P_sub` states: its class token and its sub-patches,
// the class token attended in every layer and dropped only before the merger (README answer (f),
// the oracle's `cu_seqlens` counting it at `:1681`). `P_sub = merge^2 * h * w` sub-patch rows, `h *
// w` merged text tokens (D4). The tables of one image are packed for its segment alone, so a tower
// call over a packed multi-image sequence places item `i` at `cu_seqlens[i]`.
//
//   * `table_indices` / `table_weights`: the four bilinear taps into the `posemb_grid_size`^2
//   learned
//     position table for every sub-patch, `align_corners=False`, in the operand order of
//     `vision_utils._interpolation_axis_taps_weights` and its merge-block patch order. The FP32
//     weights are the oracle's bit for bit; they are the `(table[idx] * w).sum(1)` operands of
//     `Inkling2VisionEmbeddings` (FP32, one round before the add, `:1340-1341`, D5).
//   * `rope_positions`: the axial 2-D RoPE ids of the segment rows, column 0 the height axis and
//     column 1 the width axis, patches one-based and the class token (0, 0) (`:1692-1693`; the
//     rotary embedding of a (0, 0) row is the identity, so no kernel special case).
//   * `patch_index`: the segment row of every payload row, i.e. where the patchify output is
//   scattered
//     around the class token (`:1683-1684`, and the merger's gather at `:1702`).
//   * `cu_seqlens`: the cumulative segment lengths of the built images, as the oracle's
//     `F.pad((patches_per_image + 1).cumsum(0), (1, 0))` (`:1681`).
//
// The text-side splice positions (the prompt tokens the merged vectors replace) come with the
// prompt-token side of admission, not here: the placeholder run of each image, which is what fixes
// them, is `frontend::image_token_runs`' (M7 wires both into the forward).

#include "models/inkling2/config.h"
#include "models/inkling2/frontend/processor.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2 {

// One image of a prepared prompt as the patch payload left it: `grid` is the processor's
// `image_grid_thw` row for it and `patch_begin` the payload row its first sub-patch occupies in the
// request's packed payload.
struct VisionItemGeometry {
    frontend::VisionGrid grid;
    std::uint32_t patch_begin = 0;
};

// One image's extents, fixed before any table exists: where its payload rows start in the request's
// packed payload, its sub-patch, merged-token and segment sizes.
struct VisionItemPlan {
    std::uint32_t patch_begin    = 0;
    std::uint32_t patch_count    = 0; // P_sub: merge^2 * h * w sub-patch rows
    std::uint32_t merged_count   = 0; // h * w merged tokens, the image's placeholder run length
    std::uint32_t segment_length = 0; // 1 + P_sub: the class token and its sub-patches
};

// The geometry of every image of a request: validated grids, the packed payload and sequence
// extents, and the oracle's `cu_seqlens` over the whole request. `merge_size` and
// `posemb_grid_size` are the two config values the tables depend on.
struct VisionControlPlan {
    std::uint32_t merge_size       = 0;
    std::uint32_t posemb_grid_size = 0;
    std::vector<VisionItemPlan> items;
    std::uint32_t patch_rows    = 0; // every image's payload rows
    std::uint32_t sequence_rows = 0; // every image's class token and sub-patches
    std::vector<std::int32_t> cu_seqlens;
};

// One image's control tables, packed for its own segment; the class-token row is row 0 everywhere.
// The goldens pack the images of one call in prompt order, which is `cu_seqlens` in front of these
// per-image rows.
struct VisionItemControl {
    VisionItemPlan plan;
    std::vector<std::int32_t> rope_positions; // [segment_length, 2] axis pairs, row-major
    std::vector<std::int32_t> table_indices;  // [patch_count, 4] into the posemb table, row-major
    std::vector<float> table_weights;         // [patch_count, 4] FP32 bilinear weights
    std::vector<std::int32_t> patch_index;    // [patch_count] segment row of each payload row
};

// The tables of the built images (`item_begin` and after) with the cumulative layout of the packed
// tower sequence they will run in.
struct VisionControl {
    std::uint32_t item_begin = 0;
    std::vector<VisionItemControl> items;
    std::vector<std::int32_t> cu_seqlens; // [items + 1] cumulative segment lengths, from 0
};

// The geometry of `items` under `config`: every grid must be a single frame with positive tiles and
// `patch_begin` must be the next canonical range of the packed payload, so the payload the
// processor wrote and the tables agree. Throws std::invalid_argument on a grid or payload range
// that is not, and std::overflow_error on an extent a table cannot be addressed with.
[[nodiscard]] VisionControlPlan plan_vision_control(std::span<const VisionItemGeometry> items,
                                                    const VisionConfig& config);

// The tables for the images `item_begin` and after. A chunk of a suffix whose prefix already
// covered earlier images builds only its own items; `cu_seqlens` then covers the built images
// alone, which is what a per-call tower launch indexes by. Every plan item's extents are matched
// against its grid before any table is sized from the plan. Throws std::invalid_argument when
// `plan` does not cover or does not describe `items`.
[[nodiscard]] VisionControl build_vision_control(std::span<const VisionItemGeometry> items,
                                                 const VisionControlPlan& plan,
                                                 std::uint32_t item_begin);

} // namespace ninfer::models::inkling2
