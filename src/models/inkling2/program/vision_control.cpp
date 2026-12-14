#include "models/inkling2/program/vision_control.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

// Four taps per sub-patch: two per axis of the separable bilinear kernel.
constexpr std::size_t kTaps = 4;

std::uint64_t checked_u64(std::uint64_t value, const char* label) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(std::string("vision control ") + label + " exceeds uint32");
    }
    return value;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string("vision control ") + label + " exceeds int32");
    }
    return static_cast<std::int32_t>(value);
}

// One axis of the bilinear resampling of the learned posemb table: position `index` of an axis of
// `size` patches, into a table with `side` rows on that axis. The operand order is the oracle's,
// `transformers/vision_utils.py::_interpolation_axis_taps_weights` (align_corners=False, `border`
// padding): src = RN32(RN32(RN32((index + 0.5) * side) / size) - 0.5) for the half-pixel-centered
// mapping, taps = clamp(floor(src) + {0, 1}, 0, side - 1), and
// weight = clamp(1 - |RN32(src - floor(src)) - offset|, min = 0).
//
// Nothing here may be fused or reordered, because the goldens are the oracle's FP32 bits: a
// precomputed `side / size` constant already changes 256 of the 768 weights of the 320x240 fixture,
// and the direct {1 - frac, frac} pair instead of the two-round distance form is a different
// function too (tools/inkling2_vision/README.md).
struct AxisTaps {
    std::int32_t first  = 0;
    std::int32_t second = 0;
    float first_weight  = 0.0F;
    float second_weight = 0.0F;
};

AxisTaps axis_taps(std::int32_t index, std::int32_t size, std::int32_t side) {
    const float source =
        (static_cast<float>(index) + 0.5F) * static_cast<float>(side) / static_cast<float>(size) -
        0.5F;
    const float base       = std::floor(source);
    const std::int32_t low = static_cast<std::int32_t>(base);
    const float distance   = source - base;
    return AxisTaps{
        .first         = std::max(low, 0),
        .second        = std::min(low + 1, side - 1),
        .first_weight  = std::max(1.0F - std::abs(distance), 0.0F),
        .second_weight = std::max(1.0F - std::abs(distance - 1.0F), 0.0F),
    };
}

// The sub-patch grid of one image: merge tiles of the merged grid, the tower's `patch_grid_thw`
// (`modeling_inkling2.py:1677`).
struct PatchGrid {
    std::int32_t height = 0;
    std::int32_t width  = 0;
};

PatchGrid patch_grid(const frontend::VisionGrid& grid, std::int32_t merge) {
    return PatchGrid{
        .height =
            checked_i32(static_cast<std::uint64_t>(grid.height) * static_cast<std::uint64_t>(merge),
                        "patch grid height"),
        .width =
            checked_i32(static_cast<std::uint64_t>(grid.width) * static_cast<std::uint64_t>(merge),
                        "patch grid width"),
    };
}

} // namespace

VisionControlPlan plan_vision_control(std::span<const VisionItemGeometry> items,
                                      const VisionConfig& config) {
    const std::uint64_t merge = config.merge_size;
    const std::uint64_t side  = config.posemb_grid_size;
    if (merge == 0 || side == 0) {
        throw std::invalid_argument("vision control merge and posemb grid sizes must be positive");
    }
    // A tap index is row * side + column, so the table side must keep it inside int32.
    if (side > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) / side) {
        throw std::overflow_error("vision control posemb table exceeds int32 indexing");
    }
    VisionControlPlan plan{
        .merge_size       = static_cast<std::uint32_t>(merge),
        .posemb_grid_size = static_cast<std::uint32_t>(side),
    };
    plan.items.reserve(items.size());
    std::uint64_t patch_rows    = 0;
    std::uint64_t sequence_rows = 0;
    plan.cu_seqlens.push_back(0);
    for (const VisionItemGeometry& item : items) {
        if (item.grid.height == 0 || item.grid.width == 0) {
            throw std::invalid_argument(
                "vision control grid has no tiles: " + std::to_string(item.grid.height) + "x" +
                std::to_string(item.grid.width));
        }
        // One frame only, and a payload range that is the next canonical one of the packed request;
        // patch_row_count is what refuses a multi-frame grid (D6).
        const std::uint64_t sub_patches = frontend::patch_row_count(config, item.grid);
        const std::uint64_t merged      = frontend::merged_token_count(item.grid);
        if (item.patch_begin != static_cast<std::uint32_t>(patch_rows)) {
            throw std::invalid_argument(
                "vision control payload ranges are not canonical: expected " +
                std::to_string(patch_rows) + ", got " + std::to_string(item.patch_begin));
        }
        patch_rows += sub_patches;
        sequence_rows += sub_patches + 1; // this image's class token
        plan.items.push_back(VisionItemPlan{
            .patch_begin  = item.patch_begin,
            .patch_count  = static_cast<std::uint32_t>(checked_u64(sub_patches, "patch count")),
            .merged_count = static_cast<std::uint32_t>(checked_u64(merged, "merged count")),
            .segment_length =
                static_cast<std::uint32_t>(checked_u64(sub_patches + 1, "segment length")),
        });
        plan.cu_seqlens.push_back(checked_i32(sequence_rows, "cumulative sequence length"));
    }
    plan.patch_rows = static_cast<std::uint32_t>(checked_u64(patch_rows, "packed patch rows"));
    plan.sequence_rows =
        static_cast<std::uint32_t>(checked_u64(sequence_rows, "packed sequence rows"));
    return plan;
}

VisionControl build_vision_control(std::span<const VisionItemGeometry> items,
                                   const VisionControlPlan& plan, std::uint32_t item_begin) {
    if (plan.items.size() != items.size() || item_begin > items.size() ||
        plan.cu_seqlens.size() != items.size() + 1) {
        throw std::invalid_argument("vision control plan does not cover the prepared media");
    }
    const std::int32_t merge = checked_i32(plan.merge_size, "merge size");
    const std::int32_t side  = checked_i32(plan.posemb_grid_size, "posemb grid size");
    if (merge <= 0 || side <= 0) {
        throw std::invalid_argument("vision control plan has no geometry");
    }
    // The table index is `axis * side + axis` in int32: refuse a side whose square leaves int32
    // before any table is built (`plan_vision_control` pins the same bound for a plan it builds).
    checked_i32(static_cast<std::uint64_t>(side) * static_cast<std::uint64_t>(side),
                "posemb table entries");

    VisionControl control;
    control.item_begin = item_begin;
    control.items.reserve(items.size() - item_begin);
    control.cu_seqlens.push_back(0);

    for (std::size_t index = item_begin; index < items.size(); ++index) {
        VisionItemControl built;
        built.plan           = plan.items[index];
        const PatchGrid grid = patch_grid(items[index].grid, merge);
        // Validate the plan against the grids BEFORE sizing any table from the plan: a plan built
        // from different grids (a stale re-admission) must be refused, not written past the
        // allocation it describes.
        const std::uint64_t grid_patches =
            static_cast<std::uint64_t>(grid.height) * static_cast<std::uint64_t>(grid.width);
        if (grid_patches != built.plan.patch_count ||
            built.plan.merged_count != grid_patches / (static_cast<std::uint64_t>(merge) *
                                                       static_cast<std::uint64_t>(merge)) ||
            built.plan.segment_length != 1U + built.plan.patch_count) {
            throw std::invalid_argument("vision control plan does not describe the prepared media");
        }
        const std::size_t rows = built.plan.patch_count;
        built.rope_positions.assign((rows + 1) * 2, 0); // the class row stays (0, 0)
        built.table_indices.resize(rows * kTaps);
        built.table_weights.resize(rows * kTaps);
        built.patch_index.resize(rows);

        // Patches in merge-block order (block row, block column, inner row, inner column): the
        // order of the oracle's taps (`get_vision_interpolation_indices_and_weights` with
        // `spatial_merge_size = merge`) and of its rope ids (`get_vision_position_ids`), which is
        // the order the processor packed the payload in and the order the merger reads it four rows
        // at a time (README answer (e)).
        std::size_t patch = 0;
        for (std::int32_t block_row = 0; block_row < grid.height / merge; ++block_row) {
            for (std::int32_t block_col = 0; block_col < grid.width / merge; ++block_col) {
                for (std::int32_t inner_row = 0; inner_row < merge; ++inner_row) {
                    for (std::int32_t inner_col = 0; inner_col < merge; ++inner_col) {
                        const std::int32_t row = block_row * merge + inner_row;
                        const std::int32_t col = block_col * merge + inner_col;
                        const AxisTaps axis_y  = axis_taps(row, grid.height, side);
                        const AxisTaps axis_x  = axis_taps(col, grid.width, side);
                        const std::size_t at   = patch * kTaps;
                        // The separable outer product, tap order (y0, y1) then (x0, x1), as the
                        // oracle's `(h_taps * side + w_taps)` and `(h_weights * w_weights)`
                        // products.
                        built.table_indices[at + 0] = axis_y.first * side + axis_x.first;
                        built.table_indices[at + 1] = axis_y.first * side + axis_x.second;
                        built.table_indices[at + 2] = axis_y.second * side + axis_x.first;
                        built.table_indices[at + 3] = axis_y.second * side + axis_x.second;
                        built.table_weights[at + 0] = axis_y.first_weight * axis_x.first_weight;
                        built.table_weights[at + 1] = axis_y.first_weight * axis_x.second_weight;
                        built.table_weights[at + 2] = axis_y.second_weight * axis_x.first_weight;
                        built.table_weights[at + 3] = axis_y.second_weight * axis_x.second_weight;
                        // Every patch follows its image's class token and is one-based on both axes
                        // (`modeling_inkling2.py:1683-1684` and `:1692-1693`).
                        built.patch_index[patch] = static_cast<std::int32_t>(1 + patch);
                        built.rope_positions[(1 + patch) * 2 + 0] = row + 1;
                        built.rope_positions[(1 + patch) * 2 + 1] = col + 1;
                        ++patch;
                    }
                }
            }
        }
        if (patch != rows) {
            throw std::logic_error("vision control grid does not cover its patch count");
        }
        control.items.push_back(std::move(built));
        // The per-image tables above are grid-derived; the plan's packed extents (validated to
        // match those grids) govern placement in the request payload, the cu here covers only the
        // built chunk.
        control.cu_seqlens.push_back(static_cast<std::int32_t>(control.cu_seqlens.back()) +
                                     static_cast<std::int32_t>(rows + 1));
    }
    return control;
}

} // namespace ninfer::models::inkling2
