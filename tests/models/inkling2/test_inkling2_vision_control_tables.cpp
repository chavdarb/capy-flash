// Inkling 2 Vision host control and patch math (src/models/inkling2/program/vision_control.*,
// frontend/processor.*, frontend/prompt_layout.*), CPU only, byte-exact against the M0 goldens
// (tools/inkling2_vision/golden.py, tools/inkling2_vision/README.md).
//
// 1. Control tables: for every table fixture the plan and the built tables reproduce the oracle's
//    `image_grid_thw`-derived tensors bit for bit - the posemb bilinear taps and FP32 weights, the
//    axial rope ids including the (0, 0) class rows, the patch indices around the class token, and
//    the `cu_seqlens`; a suffix chunk (`item_begin > 0`) reproduces the packed slices of the images
//    it actually builds, and impossible geometries are refused.
// 2. Patch payload: for every payload fixture the whole host path - source RGB8 bytes, tile-grid
//    pad, one-rounded normalization, merge-block packing - reproduces the oracle's `pixel_values`
//    FP32 bits and its BF16 round, in the tile-to-sub-patch order the tower reads them.
// 3. Normalization: the fused `RN32((v - 127.5) / 127.5)` and its BF16 round match the 257-level
//    enumeration and differ from the two deviating forms wherever the oracle says they differ.
// 4. Placeholder runs: the `<|unused_200054|>` runs of an encoded prompt expand to each image's
//    merged token count, and any disagreement between runs and grids is refused.
// 5. The embedded golden copies are tied to the committed npz bytes by the manifest SHA-256s
//    (recomputed here, with the SHA-256 itself self-checked on the FIPS vectors).

#include "fixtures/inkling2_vision/inkling2_vision_golden.h"
#include "models/inkling2/config.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/frontend/prompt_layout.h"
#include "models/inkling2/program/vision_control.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::testing::inkling2_vision;
namespace frontend = ninfer::models::inkling2::frontend;
using inkling2::VisionConfig;

// The released tower's geometry (the same members test_inkling2_vision_config parses from the
// checkpoint); the tables and the payload depend on patch/merge/posemb only.
VisionConfig tower_config() {
    return VisionConfig{
        .depth               = 23,
        .hidden_size         = 1024,
        .num_heads           = 16,
        .mlp_ratio           = 4,
        .layer_norm_eps      = 1e-5F,
        .patch_size          = 20,
        .merge_size          = 2,
        .posemb_grid_size    = 32,
        .temporal_patch_size = 2,
        .projection_hidden   = 4096,
        .text_hidden_size    = 2304,
    };
}

// ---------------------------------------------------------------- hex golden decoding

std::vector<std::uint8_t> hex_bytes(std::string_view hex) {
    const auto nibble = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9') { return static_cast<std::uint8_t>(c - '0'); }
        if (c >= 'a' && c <= 'f') { return static_cast<std::uint8_t>(c - 'a' + 10); }
        throw std::logic_error("golden hex string holds a non-digit");
    };
    if (hex.size() % 2 != 0) { throw std::logic_error("golden hex string has odd length"); }
    std::vector<std::uint8_t> bytes(hex.size() / 2);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(nibble(hex[2 * i]) * 16 + nibble(hex[2 * i + 1]));
    }
    return bytes;
}

// A little-endian typed view of an embedded golden array.
std::vector<std::int32_t> golden_i32(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::int32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<std::uint16_t> golden_u16(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

// The bits of every FP32 golden value; comparisons below are bit comparisons, never `==`.
std::vector<std::uint32_t> golden_f32_bits(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::uint32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::uint32_t bits_of(float value) {
    return static_cast<std::uint32_t>(std::bit_cast<std::uint32_t>(value));
}

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

template <class T>
void require_sequence(std::span<const T> built, std::span<const T> golden, std::string_view label) {
    if (built.size() != golden.size()) {
        fail(std::string(label) + ": " + std::to_string(built.size()) + " values, golden holds " +
             std::to_string(golden.size()));
    }
    for (std::size_t i = 0; i < golden.size(); ++i) {
        if (built[i] != golden[i]) {
            fail(std::string(label) + ": value " + std::to_string(i) + " is " +
                 std::to_string(static_cast<long long>(built[i])) + ", golden holds " +
                 std::to_string(static_cast<long long>(golden[i])));
        }
    }
}

void require_f32_bits(std::span<const float> built, std::span<const std::uint32_t> golden_bits,
                      std::string_view label) {
    if (built.size() != golden_bits.size()) {
        fail(std::string(label) + ": " + std::to_string(built.size()) + " values, golden holds " +
             std::to_string(golden_bits.size()));
    }
    for (std::size_t i = 0; i < golden_bits.size(); ++i) {
        if (bits_of(built[i]) != golden_bits[i]) {
            fail(std::string(label) + ": bits " + std::to_string(i) + " are " +
                 std::to_string(bits_of(built[i])) + ", golden holds " +
                 std::to_string(golden_bits[i]));
        }
    }
}

template <class Fn>
void rejects_with(Fn&& fn, std::string_view needle, const char* label) {
    try {
        fn();
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(needle) == std::string_view::npos) {
            fail(std::string(label) + ": refused with an unexpected message: " + error.what());
        }
        return;
    }
    fail(label);
}

// ---------------------------------------------------------------- control tables

// The fixture geometry as the processor would hand it over: grids in prompt order, each image's
// payload rows the next canonical range of the packed payload.
std::vector<inkling2::VisionItemGeometry> fixture_geometry(const GoldenTables& fixture) {
    const std::vector<std::int32_t> grids = golden_i32(fixture.grid);
    std::vector<inkling2::VisionItemGeometry> items;
    std::uint32_t patch_begin = 0;
    for (int image = 0; image < fixture.images; ++image) {
        items.push_back(inkling2::VisionItemGeometry{
            .grid =
                frontend::VisionGrid{
                    .temporal = static_cast<std::uint32_t>(grids[image * 3 + 0]),
                    .height   = static_cast<std::uint32_t>(grids[image * 3 + 1]),
                    .width    = static_cast<std::uint32_t>(grids[image * 3 + 2]),
                },
            .patch_begin = patch_begin,
        });
        patch_begin =
            static_cast<std::uint32_t>(patch_begin + std::uint32_t(grids[image * 3 + 1]) *
                                                         std::uint32_t(grids[image * 3 + 2]) * 4U);
    }
    return items;
}

// The packed payload row where image `image` starts: the tiles of every prior image, four sub-patch
// rows each.
std::uint32_t fixture_patch_begin(const std::vector<std::int32_t>& grids, std::size_t image) {
    std::uint32_t begin = 0;
    for (std::size_t prior = 0; prior < image; ++prior) {
        begin += std::uint32_t(grids[prior * 3 + 1]) * std::uint32_t(grids[prior * 3 + 2]) * 4U;
    }
    return begin;
}

void check_tables(const GoldenTables& fixture) {
    const std::string at(fixture.name);
    const std::vector<std::int32_t> rope_gold             = golden_i32(fixture.rope);
    const std::vector<std::int32_t> index_gold            = golden_i32(fixture.indices);
    const std::vector<std::uint32_t> weight_gold          = golden_f32_bits(fixture.weights);
    const std::vector<std::int32_t> patch_gold            = golden_i32(fixture.patch_index);
    const std::vector<std::int32_t> cu_gold               = golden_i32(fixture.cu_seqlens);
    const std::vector<std::int32_t> grids                 = golden_i32(fixture.grid);
    const std::vector<inkling2::VisionItemGeometry> items = fixture_geometry(fixture);

    const inkling2::VisionControlPlan plan = inkling2::plan_vision_control(items, tower_config());
    if (plan.merge_size != 2 || plan.posemb_grid_size != 32) {
        fail(at + ": the plan lost the tower geometry");
    }
    if (plan.patch_rows != fixture.patches || plan.sequence_rows != fixture.sequence_rows) {
        fail(at + ": packed extents " + std::to_string(plan.patch_rows) + "/" +
             std::to_string(plan.sequence_rows) + ", golden " + std::to_string(fixture.patches) +
             "/" + std::to_string(fixture.sequence_rows));
    }
    require_sequence<std::int32_t>(plan.cu_seqlens, cu_gold, (at + ": plan cu_seqlens").c_str());
    for (std::size_t image = 0; image < items.size(); ++image) {
        const std::int32_t tiles             = grids[image * 3 + 1] * grids[image * 3 + 2];
        const inkling2::VisionItemPlan& item = plan.items[image];
        if (item.patch_begin != fixture_patch_begin(grids, image) ||
            item.patch_count != 4 * tiles || item.merged_count != std::uint32_t(tiles) ||
            item.segment_length != 4 * tiles + 1) {
            fail(at + ": item " + std::to_string(image) + " plan extents are not the oracle's");
        }
    }

    const inkling2::VisionControl control = inkling2::build_vision_control(items, plan, 0);
    if (control.items.size() != items.size() || control.item_begin != 0) {
        fail(at + ": the control built the wrong number of images");
    }
    require_sequence<std::int32_t>(control.cu_seqlens, cu_gold, (at + ": cu_seqlens").c_str());
    // The goldens pack the images in prompt order; the control holds the same rows per image, so
    // item i's rows compare against the golden slice [cu[i], cu[i + 1]) of every table.
    for (std::size_t image = 0; image < control.items.size(); ++image) {
        const inkling2::VisionItemControl& item = control.items[image];
        const std::size_t row_begin             = std::size_t(cu_gold[image]);
        const std::size_t row_end               = std::size_t(cu_gold[image + 1]);
        require_sequence<std::int32_t>(
            item.rope_positions, {rope_gold.data() + row_begin * 2, (row_end - row_begin) * 2},
            (at + ": rope item " + std::to_string(image)).c_str());
        // The patch-packed tables hold one row per sub-patch, without the class token: the packed
        // patch row of image i is cu[i] - i.
        const std::size_t patch_begin = row_begin - image;
        const std::size_t patch_rows  = row_end - row_begin - 1;
        require_sequence<std::int32_t>(
            item.table_indices, {index_gold.data() + patch_begin * 4, patch_rows * 4},
            (at + ": posemb taps item " + std::to_string(image)).c_str());
        require_f32_bits(item.table_weights, {weight_gold.data() + patch_begin * 4, patch_rows * 4},
                         (at + ": posemb weights item " + std::to_string(image)).c_str());
        // The golden patch_index counts the packed sequence, the table the segment: the golden row
        // of an item's row r is cu[i] + r.
        std::vector<std::int32_t> patch_local(patch_rows);
        for (std::size_t r = 0; r < patch_rows; ++r) {
            patch_local[r] = item.patch_index[r] + cu_gold[image];
        }
        require_sequence<std::int32_t>(
            patch_local, {patch_gold.data() + patch_begin, patch_rows},
            (at + ": patch_index item " + std::to_string(image)).c_str());
        // The class row of every item is (0, 0) and carries no table row: checked structurally.
        if (item.rope_positions.size() != (item.plan.segment_length) * 2 ||
            item.rope_positions[0] != 0 || item.rope_positions[1] != 0 ||
            item.table_indices.size() != std::size_t(item.plan.patch_count) * 4 ||
            item.table_weights.size() != std::size_t(item.plan.patch_count) * 4 ||
            item.patch_index.size() != std::size_t(item.plan.patch_count)) {
            fail(at + ": item " + std::to_string(image) + " tables have the wrong shape");
        }
    }

    // A suffix chunk that reuses a prefix builds its own images only, and its rows are exactly the
    // packed golden slices of those images; cu_seqlens restarts for the call.
    if (items.size() > 1) {
        const inkling2::VisionControl suffix = inkling2::build_vision_control(items, plan, 1);
        if (suffix.items.size() != items.size() - 1 || suffix.item_begin != 1) {
            fail(at + ": the suffix chunk built the wrong images");
        }
        std::vector<std::int32_t> suffix_cu{0};
        for (std::size_t image = 1; image < items.size(); ++image) {
            suffix_cu.push_back(suffix_cu.back() + plan.items[image].segment_length);
        }
        require_sequence<std::int32_t>(suffix.cu_seqlens, suffix_cu,
                                       (at + ": suffix cu_seqlens").c_str());
        for (std::size_t built = 0; built < suffix.items.size(); ++built) {
            const std::size_t image = built + 1;
            require_sequence<std::int32_t>(suffix.items[built].rope_positions,
                                           {rope_gold.data() + std::size_t(cu_gold[image]) * 2,
                                            std::size_t(plan.items[image].segment_length) * 2},
                                           (at + ": suffix rope").c_str());
        }
    }
    // Building past the last image yields no tables at all; one image is then re-derivable alone.
    const inkling2::VisionControl none =
        inkling2::build_vision_control(items, plan, static_cast<std::uint32_t>(items.size()));
    if (!none.items.empty() || none.cu_seqlens.size() != 1 || none.cu_seqlens[0] != 0) {
        fail(at + ": building past the last image produced tables");
    }
}

void check_table_rejections() {
    const VisionConfig config = tower_config();
    const std::vector<inkling2::VisionItemGeometry> two_frames{{frontend::VisionGrid{2, 1, 1}, 0}};
    const std::vector<inkling2::VisionItemGeometry> no_tiles_grid{
        {frontend::VisionGrid{1, 0, 2}, 0}};
    const std::vector<inkling2::VisionItemGeometry> offset_start{
        {frontend::VisionGrid{1, 1, 1}, 4}};
    const std::vector<inkling2::VisionItemGeometry> detached_second{
        {frontend::VisionGrid{1, 1, 1}, 0}, {frontend::VisionGrid{1, 2, 3}, 8}};
    rejects_with([&] { (void)inkling2::plan_vision_control(two_frames, config); }, "one frame",
                 "a two-frame grid was planned");
    rejects_with([&] { (void)inkling2::plan_vision_control(no_tiles_grid, config); }, "no tiles",
                 "a grid without tiles was planned");
    rejects_with([&] { (void)inkling2::plan_vision_control(offset_start, config); },
                 "not canonical", "a payload range outside the packed order was planned");
    // The payload ranges must chain: a second image that does not start where the first ends.
    rejects_with([&] { (void)inkling2::plan_vision_control(detached_second, config); },
                 "not canonical", "a non-contiguous payload was planned");
    // A plan that does not describe the media of the call is refused, both with a wrong item count
    // and with a broken cumulative layout.
    const std::vector<inkling2::VisionItemGeometry> items{{frontend::VisionGrid{1, 1, 1}, 0},
                                                          {frontend::VisionGrid{1, 2, 3}, 4}};
    const inkling2::VisionControlPlan plan = inkling2::plan_vision_control(items, config);
    inkling2::VisionControlPlan shorter;
    shorter.merge_size       = plan.merge_size;
    shorter.posemb_grid_size = plan.posemb_grid_size;
    shorter.items            = {plan.items[0]};
    shorter.patch_rows       = plan.items[0].patch_count;
    shorter.sequence_rows    = plan.items[0].segment_length;
    shorter.cu_seqlens       = {0, static_cast<std::int32_t>(plan.items[0].segment_length)};
    rejects_with([&] { (void)inkling2::build_vision_control(items, shorter, 0); }, "does not cover",
                 "a plan for one image built two");
    inkling2::VisionControlPlan broken_cu = plan;
    broken_cu.cu_seqlens.pop_back();
    rejects_with([&] { (void)inkling2::build_vision_control(items, broken_cu, 0); },
                 "does not cover", "a plan with a short cu_seqlens built tables");
    rejects_with([&] { (void)inkling2::build_vision_control(items, plan, 3); }, "does not cover",
                 "building past the media was accepted");
    // A plan of the right shape but of another grid (a stale re-admission) is refused before any
    // table is sized from it: the extents must match the grids, not merely the item count.
    inkling2::VisionControlPlan stale_patches = plan;
    stale_patches.items[1].patch_count        = plan.items[1].patch_count * 2;
    rejects_with([&] { (void)inkling2::build_vision_control(items, stale_patches, 0); },
                 "does not describe", "a plan whose patch count contradicted the grid built");
    inkling2::VisionControlPlan stale_merged = plan;
    stale_merged.items[0].merged_count       = 2; // the 1x1-tile grid merges to exactly one token
    rejects_with([&] { (void)inkling2::build_vision_control(items, stale_merged, 0); },
                 "does not describe", "a plan whose merged count contradicted the grid built");
    // The processor's own refusals: no pixels, and a tower without a tile geometry.
    rejects_with([&] { (void)frontend::image_grid(config, 0, 5); }, "pixels",
                 "an empty image was gridded");
    VisionConfig no_tiles = config;
    no_tiles.patch_size   = 0;
    rejects_with([&] { (void)frontend::image_grid(no_tiles, 9, 9); }, "tile size",
                 "a tower without a tile size gridded an image");
}

// ---------------------------------------------------------------- patch payload

// The payload fixture check: run the host path over the fixture's source bytes and compare against
// the oracle's tile-form pixels. The tower reads each tile as [merge, patch, merge, patch, C]
// transposed to [merge, merge, patch, patch, C] (modeling_inkling2.py:1327), so the payload row
// (tile, my, mx) at (py, px, c) is the golden byte (tile, my * patch + py, mx * patch + px, c).
void check_pixels(const GoldenPixels& fixture) {
    const std::string at(fixture.name);
    const std::vector<std::uint8_t> source = hex_bytes(fixture.source);
    const std::vector<std::int32_t> grid   = golden_i32(fixture.grid);
    const std::uint32_t tile               = frontend::tile_size(tower_config());
    const std::uint32_t patch              = tower_config().patch_size;
    const std::uint32_t merge              = tower_config().merge_size;
    if (fixture.tile_features != static_cast<int>(tile * tile * 3) || tile != 40) {
        fail(at + ": the fixture geometry moved");
    }
    frontend::RgbImage image{
        .width  = static_cast<std::uint32_t>(fixture.source_width),
        .height = static_cast<std::uint32_t>(fixture.source_height),
        .rgb    = source,
    };
    const frontend::PreparedPatches patches = frontend::prepare_image(tower_config(), image);
    if (patches.grid.temporal != 1 || patches.grid.height != std::uint32_t(grid[1]) ||
        patches.grid.width != std::uint32_t(grid[2]) || patches.features != 1200 ||
        patches.values.size() != std::size_t(fixture.patches) * 1200) {
        fail(at + ": the prepared grid or payload size is not the oracle's");
    }
    // A tile-aligned payload holds exactly the source pixels; a padded one strictly more (the pad
    // rows and columns), never fewer.
    const std::size_t pixels = source.size();
    if (fixture.source_height % tile == 0 && fixture.source_width % tile == 0) {
        if (patches.values.size() != pixels) { fail(at + ": a tile-aligned payload changed size"); }
    } else if (patches.values.size() <= pixels) {
        fail(at + ": the padded payload did not grow past the source pixels");
    }
    const std::vector<std::uint32_t> f32_gold  = golden_f32_bits(fixture.f32);
    const std::vector<std::uint16_t> bf16_gold = golden_u16(fixture.bf16);
    for (std::uint32_t tile_row = 0; tile_row < patches.grid.height; ++tile_row) {
        for (std::uint32_t tile_col = 0; tile_col < patches.grid.width; ++tile_col) {
            const std::size_t tile_number = std::size_t(tile_row) * patches.grid.width + tile_col;
            for (std::uint32_t my = 0; my < merge; ++my) {
                for (std::uint32_t mx = 0; mx < merge; ++mx) {
                    const std::size_t row = tile_number * 4 + my * merge + mx;
                    const std::span<const float> values =
                        patches.row(static_cast<std::uint32_t>(row));
                    for (std::uint32_t y = 0; y < patch; ++y) {
                        for (std::uint32_t x = 0; x < patch; ++x) {
                            for (std::uint32_t c = 0; c < 3; ++c) {
                                const std::size_t want =
                                    ((tile_number * tile + my * patch + y) * tile + mx * patch +
                                     x) *
                                        3 +
                                    c;
                                const std::size_t got = (std::size_t(y) * patch + x) * 3 + c;
                                if (bits_of(values[got]) != f32_gold[want]) {
                                    fail(at + ": tile " + std::to_string(tile_number) + " sub (" +
                                         std::to_string(my) + "," + std::to_string(mx) +
                                         ") pixel (" + std::to_string(y) + "," + std::to_string(x) +
                                         "," + std::to_string(c) + ") normalized to " +
                                         std::to_string(bits_of(values[got])) + ", golden holds " +
                                         std::to_string(f32_gold[want]));
                                }
                                if (frontend::to_bf16(values[got]) != bf16_gold[want]) {
                                    fail(at + ": tile " + std::to_string(tile_number) +
                                         " BF16 at " + std::to_string(want));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// The pad region specifically: an image that is not a whole number of tiles pads the bottom rows
// and right columns with the normalized level -1, and the tile grid covers exactly
// ceil(height / 40) x ceil(width / 40).
void check_pad_geometry() {
    const VisionConfig config = tower_config();
    // 41 x 121: two tile rows, four tile columns; the last row and the last column are pad.
    std::vector<std::uint8_t> rgb(std::size_t(121) * 41 * 3, std::uint8_t(7));
    const frontend::RgbImage image{.width = 121, .height = 41, .rgb = rgb};
    const frontend::PreparedPatches patches = frontend::prepare_image(config, image);
    if (patches.grid.height != 2 || patches.grid.width != 4) {
        fail("the tile grid of a 41x121 image is not 2x4");
    }
    if (frontend::merged_token_count(patches.grid) != 8 ||
        frontend::patch_row_count(config, patches.grid) != 32) {
        fail("the token and patch extents of a 41x121 image are not 8 and 32");
    }
    const float padded = frontend::normalize_pixel(frontend::kPadLevel);
    // The payload row of tile (1, 3), sub-patch (0, 0): rows 40 of the image are pad, and columns
    // 120 of the sub-patch pixels inside every tile column 3 are pad.
    for (std::uint32_t row = 0; row < patches.values.size() / 1200; ++row) {
        const std::size_t tile_number = row / 4;
        const std::uint32_t tile_row = static_cast<std::uint32_t>(tile_number / patches.grid.width);
        const std::uint32_t tile_col = static_cast<std::uint32_t>(tile_number % patches.grid.width);
        const std::uint32_t my       = row % 4 / 2;
        const std::uint32_t mx       = row % 2;
        const auto values            = patches.row(row);
        for (std::uint32_t y = 0; y < 20; ++y) {
            for (std::uint32_t x = 0; x < 20; ++x) {
                const bool source_y = tile_row * 40 + my * 20 + y < 41;
                const bool source_x = tile_col * 40 + mx * 20 + x < 121;
                const float got     = values[(y * 20 + x) * 3 + 0];
                const float want    = source_y && source_x ? frontend::normalize_pixel(7) : padded;
                if (bits_of(got) != bits_of(want)) {
                    fail("pad coverage disagrees with the tile grid at row " + std::to_string(row));
                }
            }
        }
    }
    // Refused: bytes that do not cover the announced image.
    std::vector<std::uint8_t> short_rgb(40 * 40 * 3 - 1);
    rejects_with(
        [&] {
            (void)frontend::prepare_image(
                config, frontend::RgbImage{.width = 40, .height = 40, .rgb = short_rgb});
        },
        "do not cover", "an image with missing bytes was prepared");
    rejects_with(
        [&] { (void)frontend::prepare_image(config, frontend::RgbImage{.width = 1, .height = 1}); },
        "do not cover", "an image without bytes at all was prepared");
}

// ---------------------------------------------------------------- normalization

void check_norm() {
    const std::vector<std::int32_t> level      = golden_i32(kNorm.level);
    const std::vector<std::uint32_t> f32_gold  = golden_f32_bits(kNorm.f32);
    const std::vector<std::uint16_t> bf16_gold = golden_u16(kNorm.bf16);
    const std::vector<std::uint32_t> mulsub    = golden_f32_bits(kNorm.alt_mulsub_f32);
    const std::vector<std::uint32_t> unfused   = golden_f32_bits(kNorm.alt_unfused_f32);
    const std::vector<std::uint16_t> mulsub16  = golden_u16(kNorm.alt_mulsub_bf16);
    const std::vector<std::uint16_t> unfused16 = golden_u16(kNorm.alt_unfused_bf16);
    if (level.size() != std::size_t(kNorm.count) || kNorm.count != 257) {
        fail("the normalization table is not the 257-level enumeration");
    }
    std::size_t mulsub_flips = 0, unfused_flips = 0;
    for (std::size_t i = 0; i < level.size(); ++i) {
        const float mine           = frontend::normalize_pixel(level[i]);
        const std::uint16_t mine16 = frontend::to_bf16(mine);
        if (bits_of(mine) != f32_gold[i]) {
            fail("level " + std::to_string(level[i]) + " normalizes to " +
                 std::to_string(bits_of(mine)) + " bits, the oracle holds " +
                 std::to_string(f32_gold[i]));
        }
        if (mine16 != bf16_gold[i]) {
            fail("level " + std::to_string(level[i]) + " rounds to BF16 " + std::to_string(mine16) +
                 ", the oracle holds " + std::to_string(bf16_gold[i]));
        }
        // The deviating forms must stay deviating: wherever the oracle's reference differs from an
        // alternative form, this implementation has to differ from that form at the same level.
        if (f32_gold[i] != mulsub[i] && bits_of(mine) == mulsub[i]) {
            fail("the multiply-subtract form was adopted at level " + std::to_string(level[i]));
        }
        if (f32_gold[i] != unfused[i] && bits_of(mine) == unfused[i]) {
            fail("the unfused form was adopted at level " + std::to_string(level[i]));
        }
        if (bf16_gold[i] != mulsub16[i] && mine16 == mulsub16[i]) {
            fail("the multiply-subtract BF16 round was adopted at level " +
                 std::to_string(level[i]));
        }
        // The unfused form's BF16 round hides every FP32 difference it has (manifest norm_table:
        // zero BF16 mismatches over its 128 FP32 ones), so this implementation's round must equal
        // the reference's exactly where the unfused FP32 bits do not.
        if (unfused16[i] != bf16_gold[i]) {
            fail("the unfused form flipped BF16 at level " + std::to_string(level[i]) +
                 ", where the reference round does not");
        }
        mulsub_flips += mulsub16[i] != bf16_gold[i] ? 1 : 0;
        unfused_flips += unfused[i] != f32_gold[i] ? 1 : 0;
    }
    // The README records where the deviating forms deviate: the multiply-subtract form at 207 FP32
    // levels and at BF16 exactly at level 127, the unfused form at 128 FP32 levels (its BF16 round
    // hides every FP32 difference, which is why it is not required to flip here). The fixture must
    // keep those differences, or it stops pinning the one-rounded chain.
    if (mulsub_flips == 0 || unfused_flips == 0) {
        fail("a deviating normalization form no longer deviates: the fixture lost its point");
    }
    // The pad level specifically, the README's FP32 -1.0078431 and BF16 -1.0078125.
    if (bits_of(frontend::normalize_pixel(frontend::kPadLevel)) != f32_gold[256] ||
        frontend::to_bf16(frontend::normalize_pixel(frontend::kPadLevel)) != bf16_gold[256] ||
        level[256] != -1) {
        fail("the pad level is not the 257th normalization input");
    }
}

// ---------------------------------------------------------------- placeholder runs

void check_placeholder_runs() {
    if (frontend::kImagePlaceholder != "<|unused_200054|>") {
        fail("the image placeholder is no longer the processor's token");
    }
    constexpr std::int32_t kToken = 200054;
    const std::vector<frontend::VisionGrid> images{frontend::VisionGrid{1, 1, 1},
                                                   frontend::VisionGrid{1, 2, 3}};
    const std::vector<std::size_t> lengths = frontend::image_expansion_lengths(images);
    if (lengths != std::vector<std::size_t>({1, 6})) {
        fail("the placeholder expansion lengths are not the merged token counts");
    }
    std::vector<TokenId> ids{11, 22, 33};
    ids.insert(ids.end(), 1, kToken); // img_small: one merged token
    ids.insert(ids.end(), 44);
    ids.insert(ids.end(), 6, kToken); // img_pair's second image: six merged tokens
    ids.insert(ids.end(), 55);
    const std::vector<frontend::ImageTokenRun> runs =
        frontend::image_token_runs(ids, kToken, images);
    if (runs.size() != 2 || runs[0].token_begin != 3 || runs[0].token_count != 1 ||
        runs[0].item_index != 0 || runs[1].token_begin != 5 || runs[1].token_count != 6 ||
        runs[1].item_index != 1) {
        fail("the placeholder runs are not the images' spans in the prompt");
    }
    // A run of the wrong length for its grid, a missing run, an extra run, and a video grid.
    std::vector<TokenId> short_run = ids;
    short_run.pop_back();
    short_run.erase(short_run.begin() + 10);
    rejects_with([&] { (void)frontend::image_token_runs(short_run, kToken, images); },
                 "does not match", "a short placeholder run was accepted");
    std::vector<TokenId> missing = ids;
    missing.erase(missing.begin() + 3);
    rejects_with([&] { (void)frontend::image_token_runs(missing, kToken, images); },
                 "does not match", "a merged run that lost its only token was accepted");
    std::vector<TokenId> extra = ids;
    extra.insert(extra.end(), 2, kToken);
    rejects_with([&] { (void)frontend::image_token_runs(extra, kToken, images); },
                 "more image placeholder runs", "a placeholder run without an image was accepted");
    rejects_with(
        [&] {
            const std::vector<frontend::VisionGrid> video{frontend::VisionGrid{2, 1, 1}};
            (void)frontend::image_token_runs(ids, kToken, video);
        },
        "one frame", "a multi-frame grid got a placeholder expansion");
    // Two adjacent images expand into two consecutive runs with no text between them, and the runs
    // still belong to the right images.
    std::vector<TokenId> neighbours(1, kToken);
    neighbours.insert(neighbours.end(), 6, kToken);
    const std::vector<frontend::ImageTokenRun> joined =
        frontend::image_token_runs(neighbours, kToken, images);
    if (joined.size() != 2 || joined[0].token_begin != 0 || joined[0].token_count != 1 ||
        joined[1].token_begin != 1 || joined[1].token_count != 6) {
        fail("adjacent placeholder runs were not split into one per image");
    }
    // And with no images at all, a prompt that holds the token is refused.
    rejects_with(
        [&] {
            (void)frontend::image_token_runs(ids, kToken, std::span<const frontend::VisionGrid>{});
        },
        "more image placeholder runs", "a placeholder run survived with no images");
}

// ---------------------------------------------------------------- sha-256 and digests

// A minimal SHA-256 (FIPS 180-4) to tie the embedded header to the committed npz files; the build
// has no hashing dependency. It self-checks against the standard vectors before use.
struct Sha256 {
    std::array<std::uint32_t, 8> h{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                   0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<std::uint8_t, 64> block{};
    std::size_t filled     = 0;
    std::uint64_t bytes_in = 0;

    static std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32U - n)); }

    void compress(const std::uint8_t* p) {
        static constexpr std::array<std::uint32_t, 64> k{
            // floor(frac(cbrt(p)) * 2^32) over the first 64 primes, FIPS 180-4 4.2.2; the digest
            // vectors below check the table against real SHA-256 outputs.
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
            0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
            0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
            0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
            0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
            0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
        std::array<std::uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[std::size_t(i)] = (std::uint32_t(p[4 * i]) << 24U) |
                                (std::uint32_t(p[4 * i + 1]) << 16U) |
                                (std::uint32_t(p[4 * i + 2]) << 8U) | std::uint32_t(p[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<std::uint32_t, 8> v = h;
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1  = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const std::uint32_t ch  = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const std::uint32_t t1  = v[7] + s1 + ch + k[i] + w[i];
            const std::uint32_t s0  = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const std::uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const std::uint32_t t2  = s0 + maj;
            v                       = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }
        for (std::size_t i = 0; i < 8; ++i) { h[i] += v[i]; }
    }

    void update(std::span<const std::uint8_t> data) {
        bytes_in += data.size();
        for (std::uint8_t byte : data) {
            block[filled++] = byte;
            if (filled == 64) {
                compress(block.data());
                filled = 0;
            }
        }
    }

    std::string hex() {
        const std::uint64_t total_bits = bytes_in * 8ULL;
        std::uint8_t tail[128]{}; // up to 71 bytes of padding follow at most
        std::size_t pad = 0;
        tail[pad++]     = 0x80;
        while ((filled + pad) % 64 != 56) { ++pad; }
        for (int i = 7; i >= 0; --i) {
            tail[pad++] = static_cast<std::uint8_t>(total_bits >> (8 * i));
        }
        update({tail, pad});
        if (filled != 0) { throw std::logic_error("sha256 padding is wrong"); }
        std::string out;
        for (const std::uint32_t word : h) {
            for (int i = 7; i >= 0; --i) { out += "0123456789abcdef"[(word >> (4 * i)) & 0xFU]; }
        }
        return out;
    }
};

std::string sha256_of(std::span<const std::uint8_t> data) {
    Sha256 hash;
    hash.update(data);
    return hash.hex();
}

const std::vector<std::uint8_t> kAbc{'a', 'b', 'c'};

void check_sha256_self_test() {
    if (sha256_of({}) != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ||
        sha256_of(kAbc) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        fail("the SHA-256 implementation fails its standard vectors");
    }
}

// The header's arrays came from the committed npz files: rehash each embedded file and compare
// against the manifest SHA-256 the header recorded with them.
void check_digests_against_fixtures() {
    for (int i = 0; i < kDigestCount; ++i) {
        const std::string path =
            std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/inkling2_vision/" + kDigests[i].file;
        std::ifstream file(path, std::ios::binary);
        if (!file) { fail("cannot open the committed fixture " + path); }
        const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file),
                                              std::istreambuf_iterator<char>()};
        if (sha256_of(bytes) != kDigests[i].sha256) {
            fail("the committed " + std::string(kDigests[i].file) +
                 " no longer matches the goldens embedded in the header; regenerate the header "
                 "with tools/inkling2_vision/embed_golden_header.py");
        }
    }
}

} // namespace

int main() {
    try {
        check_sha256_self_test();
        for (int i = 0; i < kTableCount; ++i) { check_tables(kTables[i]); }
        check_table_rejections();
        for (int i = 0; i < kPixelCount; ++i) { check_pixels(kPixels[i]); }
        check_pad_geometry();
        check_norm();
        check_placeholder_runs();
        check_digests_against_fixtures();
        std::cout << "OK inkling2 vision control tables\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
