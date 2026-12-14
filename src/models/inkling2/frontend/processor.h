#pragma once

// The host side of the Inkling 2 Vision patch path: an already decoded RGB8 image becomes the
// tower's patch payload. The processor's policy, pinned by the M0 goldens
// (tools/inkling2_vision/README.md answer (c)) against transformers 5.27.1
// `models/inkling2/image_processing_inkling2.py`, is:
//
//   * no interpolation of the image at all. `size = {40, 40}` is the tile size (two native 20 px
//     patches by merge 2), and the image is cut into ceil(height/40) x ceil(width/40) whole tiles,
//     bottom and right padded on the 0-255 scale with the level -1
//     (image_processing_inkling2.py:87-90);
//   * one fused rounding of every level, `RN32((v - 127.5) / 127.5)`, from the rescale factor and
//   the
//     mean/std fused by `image_processing_backends.py:329` (`_fuse_mean_std_and_rescale_factor`:
//     mean = std = 0.5 * 255 = 127.5). The pad level normalizes to FP32 -1.0078431, BF16
//     -1.0078125. `tests/fixtures/inkling2_vision/norm_table.npz` proves this form is
//     FP32-bit-exact for all 257 inputs and that its BF16 round is the tower's; the `v *
//     RN32(2/255) - 1` and the unfused
//     `(v/255 - 0.5)/0.5` forms are not (README "Normalization bit-exactness");
//   * the tiles are cut in raster order, `(rows * columns, 40, 40, 3)`, and `image_grid_thw` is
//     `[1, rows, columns]` per image (image_processing_inkling2.py:92-96).
//
// `prepare_image` writes that payload in the order the tower consumes it: one row per sub-patch,
// tile-major with the sub-patches in merge-block order and the merge block contiguous, which is the
// order of the tower's position taps, rope ids and of the merger's `[P_sub, 4 * hidden]` view
// (README answers (d) and (e), `modeling_inkling2.py:1327-1328` and `:1702-1703`). One frame only:
// `temporal_patch_size` is the parsed constant of the single-frame path, the patch vector is
// 3 * patch * patch wide and no frame is duplicated (D6 of inkling2-vision-plan.md; the released
// tower's patch embedding is `nn.Linear(3 * 20 * 20, 1024)`).
//
// Decoding the container bytes, the per-item token ceiling of --max-vision-tokens (D7: an image
// past it is refused, never downscaled) and the cross-check of the artifact's stored
// processor_config against VisionConfig belong to the request path that calls this (M5); the
// cache-owned `PreparedMediaPayload` that carries the payload into the Engine wraps these results.

#include "models/inkling2/config.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// One decoded image: RGB8, three bytes per pixel, row-major (the media decoder's output form).
struct RgbImage {
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
    std::span<const std::uint8_t> rgb;
};

// The tower's patch grid: one row of the processor's `image_grid_thw`. `height` and `width` count
// whole tiles, so `height * width` is the merged token count of the image; `temporal` is 1 for
// every image, and anything else is a video, which this model refuses (D6).
struct VisionGrid {
    std::uint32_t temporal = 1;
    std::uint32_t height   = 0;
    std::uint32_t width    = 0;
};

// The level the tile-grid pad carries on the 0-255 scale, before normalization.
inline constexpr std::int32_t kPadLevel = -1;

// The one normalization: `RN32((level - 127.5) / 127.5)`, in that operand order. Every step is a
// single FP32 rounding and no reassociation is allowed: norm_table.npz is bit-exact for this chain
// over all 257 levels, while the algebraically equal `level * RN32(2/255) - 1` moves 207 of them
// (and the BF16 at level 127) and the unfused `(v/255 - 0.5)/0.5` moves 128.
[[nodiscard]] constexpr float normalize_pixel(std::int32_t level) {
    return (static_cast<float>(level) - 127.5F) / 127.5F;
}

// One FP32 to bfloat16 bits (round-to-nearest, ties-to-even: same bits as torch's FP32->BF16):
// the single rounding of the processor's FP32 pixels to the tower's dtype
// (`modeling_inkling2.py:1687`). Midpoints occur in this domain - the M0 norm table's level-127
// analysis is one - so the tie rule is part of the contract, not a detail.
[[nodiscard]] std::uint16_t to_bf16(float value) noexcept;

// The tile size in pixels: merge_size native patches of patch_size each (40 on the released tower).
[[nodiscard]] constexpr std::uint32_t tile_size(const VisionConfig& config) {
    return config.merge_size * config.patch_size;
}

// The grid one `height` x `width` image is cut into: whole tiles, so the tile grid covers the image
// and the difference is the pad. Refused: an empty image, a tower without a tile geometry, and a
// grid past the 32-bit row and token extents the tables are addressed with.
[[nodiscard]] VisionGrid image_grid(const VisionConfig& config, std::uint32_t height,
                                    std::uint32_t width);

// The merged tokens of one grid and the length of its placeholder run in the prompt: the
// processor's `image_grid_thw[i].prod()`.
[[nodiscard]] constexpr std::uint64_t merged_token_count(const VisionGrid& grid) {
    return static_cast<std::uint64_t>(grid.temporal) * grid.height * grid.width;
}

// The tower's patch grid and its row count: every merged token covers merge^2 sub-patches, which is
// the `patch_grid_thw` the tower derives from `image_grid_thw` (`modeling_inkling2.py:1677`).
// Refused past the 32-bit extents the tables are addressed with.
[[nodiscard]] std::uint64_t patch_row_count(const VisionConfig& config, const VisionGrid& grid);

// One patch vector of one frame: 3 * patch_size * patch_size values (1200 on the released tower).
// The temporal patch size is the stride of a video, which this path does not run: it does not widen
// a frame's vector (`config.h`'s VisionConfig comment, D6).
[[nodiscard]] std::uint32_t patch_features(const VisionConfig& config);

// One image's patches: `patch_row_count(grid)` rows of `features` = 3 * patch_size * patch_size
// FP32 values, in the order the tower consumes them - tile raster order, then the sub-patches of
// the tile in merge-block order (00, 01, 10, 11), and within a sub-patch row-major (row, column,
// channel). Every value is `normalize_pixel()` of the source byte, or of `kPadLevel` in the pad.
struct PreparedPatches {
    VisionGrid grid;
    std::uint32_t features = 0;
    std::vector<float> values;

    [[nodiscard]] std::span<const float> row(std::uint32_t patch) const {
        return std::span<const float>(values).subspan(static_cast<std::size_t>(patch) * features,
                                                      features);
    }

    // The same payload in the tower's dtype: one BF16 round of every normalized value.
    [[nodiscard]] std::vector<std::uint16_t> bf16_bits() const;
};

// The payload of one image. Refused: an `image` whose rgb does not cover width x height, a grid
// outside the extents `VisionConfig` can address, and a multi-frame grid.
[[nodiscard]] PreparedPatches prepare_image(const VisionConfig& config, const RgbImage& image);

} // namespace ninfer::models::inkling2::frontend
