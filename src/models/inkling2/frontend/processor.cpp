#include "models/inkling2/frontend/processor.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2::frontend {
namespace {

constexpr std::uint64_t kChannels = 3;

std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char* label) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error(std::string("vision patch ") + label + " overflows");
    }
    return left * right;
}

std::uint32_t checked_u32(std::uint64_t value, const char* label) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(std::string("vision patch ") + label + " exceeds uint32");
    }
    return static_cast<std::uint32_t>(value);
}

std::uint32_t ceil_div(std::uint32_t value, std::uint32_t divisor) {
    return value / divisor + (value % divisor != 0 ? 1U : 0U);
}

} // namespace

std::uint16_t to_bf16(float value) noexcept {
    // Round-to-nearest, ties-to-even (same bits as torch's FP32->BF16): the one BF16 round of the
    // FP32 pixels that norm_table.npz records for all 257 normalization outputs. The tie-up bias
    // of the +0x7FFF add is cancelled by the lsb term; a ties-away form would differ at the
    // midpoints the table's level-127 analysis pins.
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

VisionGrid image_grid(const VisionConfig& config, std::uint32_t height, std::uint32_t width) {
    const std::uint64_t tile = static_cast<std::uint64_t>(tile_size(config));
    if (tile == 0) { throw std::invalid_argument("vision tile size must be positive"); }
    if (height == 0 || width == 0) { throw std::invalid_argument("image must have pixels"); }
    VisionGrid grid{
        .temporal = 1,
        .height   = ceil_div(height, static_cast<std::uint32_t>(tile)),
        .width    = ceil_div(width, static_cast<std::uint32_t>(tile)),
    };
    (void)patch_row_count(config, grid); // the same extent checks the payload builder applies
    return grid;
}

std::uint64_t patch_row_count(const VisionConfig& config, const VisionGrid& grid) {
    if (grid.temporal != 1) {
        throw std::invalid_argument(
            "vision patches come from one frame: a multi-frame grid is video");
    }
    const std::uint64_t merge = config.merge_size;
    const std::uint64_t rows =
        checked_mul(checked_mul(grid.temporal, grid.height, "grid height"),
                    checked_mul(grid.width, merge * merge, "grid width"), "patch rows");
    return checked_u32(rows, "patch rows");
}

std::uint32_t patch_features(const VisionConfig& config) {
    const std::uint64_t features =
        checked_mul(kChannels, checked_mul(config.patch_size, config.patch_size, "patch area"),
                    "patch features");
    return checked_u32(features, "patch features");
}

std::vector<std::uint16_t> PreparedPatches::bf16_bits() const {
    std::vector<std::uint16_t> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { out[i] = to_bf16(values[i]); }
    return out;
}

PreparedPatches prepare_image(const VisionConfig& config, const RgbImage& image) {
    const VisionGrid grid        = image_grid(config, image.height, image.width);
    const std::uint32_t features = patch_features(config);
    const std::uint32_t rows     = static_cast<std::uint32_t>(patch_row_count(config, grid));
    const std::size_t pixels     = static_cast<std::size_t>(image.width) * image.height * kChannels;
    if (image.rgb.size() < pixels) {
        throw std::invalid_argument("image bytes do not cover its width and height");
    }

    // Tiles in raster order, the merge block's sub-patches in (row, column) order, each sub-patch
    // as (row, column, channel): `reshape(-1, merge, patch, merge, patch, C).transpose(2, 3)`
    // followed by the flatten into the patch embedding (modeling_inkling2.py:1327-1328).
    PreparedPatches out{.grid = grid, .features = features, .values = {}};
    out.values.resize(static_cast<std::size_t>(rows) * features);
    const std::uint32_t patch = config.patch_size;
    const std::uint32_t merge = config.merge_size;
    const std::uint32_t tile  = tile_size(config);
    std::size_t cursor        = 0;
    for (std::uint32_t tile_row = 0; tile_row < grid.height; ++tile_row) {
        for (std::uint32_t tile_col = 0; tile_col < grid.width; ++tile_col) {
            for (std::uint32_t inner_row = 0; inner_row < merge; ++inner_row) {
                for (std::uint32_t inner_col = 0; inner_col < merge; ++inner_col) {
                    // The tile-to-pixel origins in 64 bits: a degenerate extreme grid (the whole
                    // uint32 patch-row budget in one tile row) has origins past 2^32 pixels, and
                    // a wrapping uint32 origin would silently misread source bytes. Every grid a
                    // real payload can hold has the same values either way.
                    const std::uint64_t origin_y =
                        static_cast<std::uint64_t>(tile_row) * tile + inner_row * patch;
                    const std::uint64_t origin_x =
                        static_cast<std::uint64_t>(tile_col) * tile + inner_col * patch;
                    for (std::uint32_t y = 0; y < patch; ++y) {
                        const std::uint64_t source_y = origin_y + y;
                        for (std::uint32_t x = 0; x < patch; ++x) {
                            const std::uint64_t source_x = origin_x + x;
                            if (source_y < image.height && source_x < image.width) {
                                const std::size_t at =
                                    (static_cast<std::size_t>(source_y) * image.width + source_x) *
                                    kChannels;
                                for (std::uint32_t channel = 0; channel < kChannels; ++channel) {
                                    out.values[cursor++] = normalize_pixel(
                                        static_cast<std::int32_t>(image.rgb[at + channel]));
                                }
                            } else {
                                // The bottom and right pad of the tile grid, on the 0-255 scale, so
                                // three pad values per pixel position of the channel-last row.
                                const float pad = normalize_pixel(kPadLevel);
                                for (std::uint32_t channel = 0; channel < kChannels; ++channel) {
                                    out.values[cursor++] = pad;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (cursor != out.values.size()) {
        throw std::logic_error("vision patch writer left a short payload");
    }
    return out;
}

} // namespace ninfer::models::inkling2::frontend
