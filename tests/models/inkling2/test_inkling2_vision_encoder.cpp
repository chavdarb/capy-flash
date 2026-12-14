// The Inkling 2 Mini Vision tower on real tower weights: the M6 stage gate and the accuracy
// bound (inkling2-vision-plan.md M6, tools/inkling2_vision/README.md acceptance). It loads an
// artifact converted with the `vision` component (LoadOptions::vision), builds the val6x6 item
// with the M3 control tables (program/vision_control.cpp, itself golden-pinned), encodes it with
// execution/vision.cpp through a VisionStageSink, and compares every captured stage against the
// M0 golden npz of the same name (tests/fixtures/inkling2_vision, read through npz_reader.h):
// the semantics gate is rel L2 <= 2e-3 per BF16 stage (the golden bits depend on the torch CPU
// kernel selection, so bit equality is not the criterion), and the accuracy bound is the merged
// output's rel L2 against the FP64 oracle <= 1.25x the manifest's recorded val6x6 bf16-vs-fp64
// floor 1.0241e-2, i.e. 1.2801e-2 (re-proved from the reader against the manifest by
// test_inkling2_npz_reader). Eager attention fails the stage gate; the stage goldens pin
// everything the merged bound alone would not.
//
// Stages the fixtures hold but this test does not compare, for semantic reasons:
// *_rope_f32 and *_posemb_f32 are inside-kernel products (no materialized Op stage of ours to
// name), *_lscale1 is fused into scaled_residual_add (the tower never materializes the LayerScale
// product; its rounding is qualified by that Op's FP64-oracle test), and *_merged_f32 is the
// informational FP32 run; the FP64 oracle covers the accuracy bound instead.
//
// EXPECTED RED on a GPU until the two pinned pending kernels land (the axial D=64 rope mode in
// src/ops/wrapper/rope.cpp and the packed attention in src/ops/softmax_attention/dense/packed):
// an encode of a real item throws "kernel pending" there. The composition, workspace and every
// other Op are qualified by this test the moment those kernels exist.
//
// The artifact is not built here (tools/convert/inkling2.py with the vision component); without
// NINFER_TEST_INKLING2_VISION_ARTIFACT the test skips (77). One CUDA device.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/load.h"
#include "models/inkling2/npz_reader.h"
#include "models/inkling2/program/vision_control.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ink  = ninfer::models::inkling2;
namespace exec = ninfer::models::inkling2::execution;
using namespace ninfer;
using namespace ninfer::testing;

namespace {

// The M6 semantics gate and the accuracy bound (1.25x the manifest's val6x6 bf16-vs-fp64
// rel L2 1.0240762112e-2; the manifest floor and its statistic are re-verified on CPU by
// test_inkling2_npz_reader against the same npz files this test reads).
constexpr double kStageRelL2       = 2.0e-3;
constexpr double kMergedRelL2Bound = 1.2801e-2;

// The encoder's stage names and the fixture member holding each golden (val6x6, the full tower;
// the smaller fixtures exist too but val6x6 exercises every stage, including a 145-row segment).
constexpr struct {
    const char* stage;
    const char* file;
    const char* member;
} kStages[] = {
    {"embed", "val6x6_embed_bf16.npz", "embed"},
    {"prenorm", "val6x6_prenorm_bf16.npz", "prenorm"},
    {"layer0_ln1", "val6x6_layer00_ln1_bf16.npz", "l0_ln1"},
    {"layer0_attn", "val6x6_layer00_attn_bf16.npz", "l0_attn"},
    {"layer0_ln2", "val6x6_layer00_ln2_bf16.npz", "l0_ln2"},
    {"layer0_mlp", "val6x6_layer00_mlp_bf16.npz", "l0_mlp"},
    {"layer0_out", "val6x6_layer00_bf16.npz", "layer0"},
    {"layer11_out", "val6x6_layer11_bf16.npz", "layer11"},
    {"layer22_out", "val6x6_layer22_bf16.npz", "layer22"},
    {"merger_fc1", "val6x6_merger_fc1_bf16.npz", "fc1"},
    {"merger_gelu", "val6x6_merger_gelu_bf16.npz", "gelu"},
    {"merged", "val6x6_merged_bf16.npz", "merged"},
};

constexpr int kStageCount = static_cast<int>(sizeof(kStages) / sizeof(kStages[0]));

// val6x6: one 6 x 6 tile grid, 144 sub-patches, one class token, 36 merged text tokens. The
// fixture's tile side is 40 (merge 2, patch 20), so the tower payload is the tile pixels split
// into sub-patches in merge-block order - the same split as tools/inkling2_vision's
// tower_payload_bits, the reference `Inkling2VisionEmbeddings.forward` performs.
constexpr std::int32_t kTiles    = 36;
constexpr std::int32_t kSide     = 40;
constexpr std::int32_t kMerge    = 2;
constexpr std::int32_t kPatch    = kSide / kMerge;
constexpr std::int32_t kPatches  = kTiles * kMerge * kMerge; // 144
constexpr std::int32_t kFeatures = kPatch * kPatch * 3;      // 1200
constexpr std::int32_t kSegment  = kPatches + 1;             // 145 with the class token
constexpr std::int32_t kMerged   = kTiles;                   // 36 text tokens
constexpr std::int32_t kHidden   = 2304;                     // the tower's text width

int failures = 0;

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

std::string fixture_dir() {
    return std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/inkling2_vision/";
}

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// ||a - b|| / ||b|| over BF16-representable values promoted to FP32 (the same promotion the
// golden comparison in tools/inkling2_vision defines).
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    if (a.size() != b.size()) { return 1.0; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return den == 0.0 ? (num == 0.0 ? 0.0 : 1.0) : std::sqrt(num) / std::sqrt(den);
}

std::vector<float> promote_bf16(const std::vector<std::uint8_t>& bits) {
    std::vector<float> out(bits.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = bf16_to_f32(std::uint16_t(bits[i * 2]) | (std::uint16_t(bits[i * 2 + 1]) << 8U));
    }
    return out;
}

// ||bf16 - f64|| / ||f64|| staying in double for both sides, so the accuracy-bound comparison is
// exactly the quantity test_inkling2_npz_reader re-derives from the FP64 oracle (the manifest
// acceptance statistic), not a float-narrowed approximation of it.
double rel_l2_bf16_f64(const std::vector<std::uint8_t>& bf16_bits,
                       const std::vector<std::uint8_t>& f64_bytes) {
    if (bf16_bits.size() / 2 != f64_bytes.size() / 8) { return 1.0; }
    const std::size_t n = bf16_bits.size() / 2;
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = double(bf16_to_f32(std::uint16_t(bf16_bits[i * 2]) |
                                            (std::uint16_t(bf16_bits[i * 2 + 1]) << 8U)));
        double b;
        std::memcpy(&b, f64_bytes.data() + i * 8, sizeof(b));
        const double d = a - b;
        num += d * d;
        den += b * b;
    }
    return den == 0.0 ? (num == 0.0 ? 0.0 : 1.0) : std::sqrt(num) / std::sqrt(den);
}

// The tower's materialized stages, copied to the host as they are produced.
class StageSink final : public exec::VisionStageSink {
public:
    StageSink() = default;

    [[nodiscard]] bool wants(std::string_view name) const override {
        for (const auto& stage : kStages) {
            if (stage.stage == name) { return true; }
        }
        return false;
    }

    void capture(std::string_view name, const Tensor& value, cudaStream_t stream) override {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint8_t> bytes(std::size_t(value.bytes()));
        CUDA_CHECK(cudaMemcpy(bytes.data(), value.data, bytes.size(), cudaMemcpyDeviceToHost));
        captured[std::string(name)] = std::move(bytes);
    }

    std::map<std::string, std::vector<std::uint8_t>> captured;
};

// The payload rows [144, 1200] from the fixture's tiles [36, 40, 40, 3], in merge-block order:
// row (tile, block_row, block_col), elements (patch_y, patch_x, channel).
std::vector<std::uint16_t> payload_rows(const NpyArray& pixels) {
    if (pixels.dtype != NpyDtype::BF16 ||
        pixels.shape != std::vector<std::int64_t>{kTiles, kSide, kSide, 3}) {
        fail("val6x6_pixels pixel_values_bf16_bits is not uint16 [36, 40, 40, 3]");
        return {};
    }
    const auto* words = reinterpret_cast<const std::uint16_t*>(pixels.bytes.data());
    std::vector<std::uint16_t> rows;
    rows.resize(std::size_t(kPatches) * kFeatures);
    for (std::int32_t tile = 0; tile < kTiles; ++tile) {
        for (std::int32_t block_row = 0; block_row < kMerge; ++block_row) {
            for (std::int32_t block_col = 0; block_col < kMerge; ++block_col) {
                const std::size_t row =
                    std::size_t(tile) * kMerge * kMerge + block_row * kMerge + block_col;
                for (std::int32_t y = 0; y < kPatch; ++y) {
                    const std::size_t source_y =
                        (std::size_t(tile) * kSide + block_row * kPatch + y) * kSide;
                    for (std::int32_t x = 0; x < kPatch; ++x) {
                        std::memcpy(&rows[row * kFeatures + (std::size_t(y) * kPatch + x) * 3],
                                    &words[(source_y + block_col * kPatch + x) * 3], 3 * 2);
                    }
                }
            }
        }
    }
    return rows;
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--artifact") { artifact = argv[++i]; }
    }
    if (artifact.empty()) {
        std::printf("SKIP: supply --artifact (NINFER_TEST_INKLING2_VISION_ARTIFACT)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("SKIP: needs one CUDA device\n");
        return 77;
    }

    // The fixture item and its tables, read through the npz reader (qualified on CPU by
    // test_inkling2_npz_reader against the manifest).
    const NpzFile pixels                     = read_npz(fixture_dir() + "val6x6_pixels.npz");
    const NpzFile tables                     = read_npz(fixture_dir() + "val6x6_tables.npz");
    const std::vector<std::uint16_t> payload = payload_rows(pixels.at("pixel_values_bf16_bits"));
    if (payload.size() != std::size_t(kPatches) * kFeatures) { return 1; }
    const auto& rope_golden   = tables.at("rope_positions_full");
    const auto& index_golden  = tables.at("interp_indices");
    const auto& weight_golden = tables.at("interp_weights");

    ExecutionContext execution(std::vector<int>{0});
    const ScopedCurrentDevice scope(0);
    artifact::Reader reader(artifact);
    models::LoadOptions options{};
    options.vision     = true;
    auto plan          = ink::plan_load(reader, options);
    auto model         = ink::materialize_model(std::move(plan), execution);
    const auto& config = model->config();
    if (!config.vision) {
        fail("the artifact has no vision component: reconvert with the vision component");
        return 1;
    }
    exec::Parameters parameters(*model, 0);
    if (!parameters.vision) {
        fail("the rank holds no Vision tower despite --vision");
        return 1;
    }
    if (config.vision->text_hidden_size != std::uint32_t(kHidden) || config.vision->depth != 23) {
        fail("the artifact's vision config is not the geometry the goldens were made with");
    }

    // The item and its control tables, through the golden-pinned M3 builder; the fixture's own
    // tables cross-check what the encoder will read.
    const ink::frontend::VisionGrid grid{1, 6, 6};
    const std::array<ink::VisionItemGeometry, 1> geometries{ink::VisionItemGeometry{grid, 0}};
    const auto control_plan = ink::plan_vision_control(geometries, *config.vision);
    const auto control      = ink::build_vision_control(geometries, control_plan, 0);
    if (control.items.size() != 1) { fail("the control plan built more than one item"); }
    const auto& item = control.items.front();
    if (item.plan.patch_count != std::uint32_t(kPatches) ||
        item.plan.merged_count != std::uint32_t(kMerged) ||
        item.plan.segment_length != std::uint32_t(kSegment)) {
        fail("the control plan disagrees with the fixture extents");
        return 1;
    }
    for (std::size_t i = 0; i < rope_golden.bytes.size() / 8; ++i) {
        const auto low = std::uint32_t(rope_golden.bytes[i * 8]) |
                         (std::uint32_t(rope_golden.bytes[i * 8 + 1]) << 8U) |
                         (std::uint32_t(rope_golden.bytes[i * 8 + 2]) << 16U) |
                         (std::uint32_t(rope_golden.bytes[i * 8 + 3]) << 24U);
        if (item.rope_positions[i] != std::int32_t(low)) {
            fail("the built rope positions differ from the fixture table");
            break;
        }
    }
    for (std::size_t i = 0; i < index_golden.bytes.size() / 8; ++i) {
        const auto low = std::uint32_t(index_golden.bytes[i * 8]) |
                         (std::uint32_t(index_golden.bytes[i * 8 + 1]) << 8U) |
                         (std::uint32_t(index_golden.bytes[i * 8 + 2]) << 16U) |
                         (std::uint32_t(index_golden.bytes[i * 8 + 3]) << 24U);
        if (item.table_indices[i] != std::int32_t(low)) {
            fail("the built posemb taps differ from the fixture table");
            break;
        }
    }
    if (std::memcmp(item.table_weights.data(), weight_golden.bytes.data(),
                    weight_golden.bytes.size()) != 0) {
        fail("the built posemb weights differ from the fixture table (FP32 bits)");
    }
    for (std::uint32_t patch = 0; patch < item.plan.patch_count; ++patch) {
        if (item.patch_index[patch] != std::int32_t(1 + patch)) {
            fail("the built patch index is not the identity the merger view assumes");
            break;
        }
    }

    exec::VisionEncoder encoder(execution.primary(), *model, *parameters.vision);
    DeviceBuffer workspace(
        exec::VisionEncoder::workspace_bytes(*config.vision, *parameters.vision, kMerged));
    DeviceBuffer output_mem(std::size_t(kHidden) * std::size_t(kMerged) * 2);
    Tensor output(output_mem.p, DType::BF16, {kHidden, kMerged});

    StageSink sink;
    exec::VisionItemView view{
        .patches = std::span(payload.data(), payload.size()),
        .control = &item,
    };
    try {
        encoder.encode(view, output, DeviceSpan{workspace.p, workspace.bytes}, &sink);
    } catch (const std::exception& error) {
        // Expected until the D=64 axial rope and packed attention kernels land (test header);
        // anything else is equally a failure of this qualification.
        fail(std::string("the tower encode threw: ") + error.what());
        return 1;
    }
    execution.primary().synchronize();

    for (const auto& stage : kStages) {
        const auto found = sink.captured.find(stage.stage);
        if (found == sink.captured.end()) {
            fail(std::string("the encoder never offered stage ") + stage.stage);
            continue;
        }
        const NpyArray& golden = read_npz(fixture_dir() + stage.file).at(stage.member);
        if (found->second.size() != golden.bytes.size()) {
            fail(std::string("stage ") + stage.stage + " has " +
                 std::to_string(found->second.size()) + " bytes, the fixture has " +
                 std::to_string(golden.bytes.size()));
            continue;
        }
        const double distance = rel_l2(promote_bf16(found->second), promote_bf16(golden.bytes));
        if (!(distance <= kStageRelL2)) {
            fail(std::string("stage ") + stage.stage + " rel L2 " + std::to_string(distance) +
                 " exceeds the 2e-3 gate");
        } else {
            std::printf("stage %-14s rel L2 %.3e\n", stage.stage, distance);
        }
    }

    if (const auto merged = sink.captured.find("merged"); merged != sink.captured.end()) {
        const NpyArray& oracle = read_npz(fixture_dir() + "val6x6_merged_f64.npz").at("merged");
        if (oracle.shape != std::vector<std::int64_t>{kMerged, kHidden}) {
            fail("the FP64 oracle is not float64 [36, 2304]");
        }
        const double distance = rel_l2_bf16_f64(merged->second, oracle.bytes);
        if (!(distance <= kMergedRelL2Bound)) {
            fail("merged rel L2 " + std::to_string(distance) + " exceeds the accuracy bound " +
                 std::to_string(kMergedRelL2Bound));
        } else {
            std::printf("merged vs FP64 oracle rel L2 %.4e (bound %.4e)\n", distance,
                        kMergedRelL2Bound);
        }
    } else {
        fail("the encoder never offered the merged output");
    }

    if (failures == 0) {
        std::printf("vision encoder: %d stages within 2e-3, merged within the bound\n",
                    kStageCount);
        return 0;
    }
    return 1;
}
