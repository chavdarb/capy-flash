// The Inkling 2 Mini Vision tower on real tower weights: the M6 stage criterion and the accuracy
// bound (inkling2-vision-plan.md M6, tools/inkling2_vision/README.md acceptance). It loads an
// artifact converted with the `vision` component (LoadOptions::vision), builds the val6x6 item
// with the M3 control tables (program/vision_control.cpp, itself golden-pinned), encodes it with
// execution/vision.cpp through a VisionStageSink, and compares every captured stage against two
// references in the M0 golden npz set (tests/fixtures/inkling2_vision, read through npz_reader.h):
// the FP64 stage activation (val6x6_<stage>_ref32.npz, the FP64 model at the same hook point) and
// the BF16 stage golden (val6x6_<stage>_bf16.npz). The semantics criterion is the same accuracy
// rule as the merged output, applied per stage: rel L2(candidate, FP64) <= 1.25 x
// rel L2(bf16 oracle, FP64), i.e. the candidate must be as close to exact arithmetic as the
// oracle is, within the same 25% same-precision budget. The BF16-oracle distance is printed as a
// diagnostic only: at `attn` the oracle's own BF16 implementation spread is ~2e-3 and it grows with
// depth, so requiring the candidate to reproduce those bits would be stricter than exact arithmetic
// (measured; see the plan's M6 row). The merged output keeps the same rule against
// val6x6_merged_f64.npz, bound 1.2801e-2 (re-proved from the reader against the manifest by
// test_inkling2_npz_reader).
//
// Stages the fixtures hold but this test does not compare, for semantic reasons:
// *_rope_f32 and *_posemb_f32 are inside-kernel products (no materialized Op stage of ours to
// name), *_lscale1 is fused into scaled_residual_add (the tower never materializes the LayerScale
// product; its rounding is qualified by that Op's FP64-oracle test), and *_merged_f32 is the
// informational FP32 run; the FP64 oracle covers the accuracy bound instead.
//
// The tower's biased projections use ops::linear's fused bias (one BF16 round of
// BF16(FP32 accumulator + bias)), the axial D=64 rope and the D=64 packed attention of the pinned
// SDPA form; the composition, workspace and every other Op are qualified by this test.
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
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

// The M6 per-stage criterion and the accuracy bound. A stage's bound is 1.25x the manifest's
// recorded bf16-vs-fp64 rel L2 at that stage (the same 25% same-precision budget as the merged
// bound, applied to exact arithmetic); the manifest value is re-derived here from the committed
// reference files within 1e-6.
constexpr double kStageBudget      = 1.25;
constexpr double kMergedRelL2Bound = 1.2801e-2;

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

// The encoder's stage names and the fixture members holding each reference (val6x6, the full
// tower; the smaller fixtures exist too but val6x6 exercises every stage, including a 145-row
// segment). `key` indexes the manifest's stage_acceptance.stages, `ref` is the FP64 reference.
constexpr struct {
    const char* stage;
    const char* file;
    const char* ref;
    const char* key;
    const char* member;
    std::int32_t columns; // segment for every tower stage, merged tokens for the merger stages
} kStages[] = {
    {"embed", "val6x6_embed_bf16.npz", "val6x6_embed_bf16_ref32.npz", "embed_bf16", "embed",
     kSegment},
    {"prenorm", "val6x6_prenorm_bf16.npz", "val6x6_prenorm_bf16_ref32.npz", "prenorm_bf16",
     "prenorm", kSegment},
    {"layer0_ln1", "val6x6_layer00_ln1_bf16.npz", "val6x6_layer00_ln1_bf16_ref32.npz",
     "layer00_ln1_bf16", "l0_ln1", kSegment},
    {"layer0_attn", "val6x6_layer00_attn_bf16.npz", "val6x6_layer00_attn_bf16_ref32.npz",
     "layer00_attn_bf16", "l0_attn", kSegment},
    {"layer0_ln2", "val6x6_layer00_ln2_bf16.npz", "val6x6_layer00_ln2_bf16_ref32.npz",
     "layer00_ln2_bf16", "l0_ln2", kSegment},
    {"layer0_mlp", "val6x6_layer00_mlp_bf16.npz", "val6x6_layer00_mlp_bf16_ref32.npz",
     "layer00_mlp_bf16", "l0_mlp", kSegment},
    {"layer0_out", "val6x6_layer00_bf16.npz", "val6x6_layer00_bf16_ref32.npz", "layer00_bf16",
     "layer0", kSegment},
    {"layer11_out", "val6x6_layer11_bf16.npz", "val6x6_layer11_bf16_ref32.npz", "layer11_bf16",
     "layer11", kSegment},
    {"layer22_out", "val6x6_layer22_bf16.npz", "val6x6_layer22_bf16_ref32.npz", "layer22_bf16",
     "layer22", kSegment},
    {"merger_fc1", "val6x6_merger_fc1_bf16.npz", "val6x6_merger_fc1_bf16_ref32.npz",
     "merger_fc1_bf16", "fc1", kMerged},
    {"merger_gelu", "val6x6_merger_gelu_bf16.npz", "val6x6_merger_gelu_bf16_ref32.npz",
     "merger_gelu_bf16", "gelu", kMerged},
};

constexpr int kStageCount = static_cast<int>(sizeof(kStages) / sizeof(kStages[0]));

int failures = 0;

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

// Where a failing stage's error sits, so a diagnosis starts from data: per-column rel L2 (the
// worst five) and per-64-row-block rel L2. Both operand vectors are the BF16-promoted values of
// one stage, [rows, columns] with the column as the outer index.
void report_stage_error_shape(const std::string& stage, const std::vector<float>& got,
                              const std::vector<float>& expected, std::int32_t columns) {
    if (columns <= 0 || got.size() != expected.size() ||
        got.size() % static_cast<std::size_t>(columns) != 0) {
        return;
    }
    const std::size_t rows = got.size() / static_cast<std::size_t>(columns);
    std::vector<double> column_error(static_cast<std::size_t>(columns), 0.0);
    std::vector<double> column_norm(static_cast<std::size_t>(columns), 0.0);
    const std::size_t blocks = (rows + 63) / 64;
    std::vector<double> block_error(blocks, 0.0);
    std::vector<double> block_norm(blocks, 0.0);
    double total_error = 0.0, total_norm = 0.0;
    for (std::size_t column = 0; column < static_cast<std::size_t>(columns); ++column) {
        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t index = column * rows + row;
            const double delta      = double(got[index]) - double(expected[index]);
            column_error[column] += delta * delta;
            column_norm[column] += double(expected[index]) * double(expected[index]);
            block_error[row / 64] += delta * delta;
            block_norm[row / 64] += double(expected[index]) * double(expected[index]);
            total_error += delta * delta;
            total_norm += double(expected[index]) * double(expected[index]);
        }
    }
    std::vector<std::size_t> order(static_cast<std::size_t>(columns));
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return column_error[a] * column_norm[b] > column_error[b] * column_norm[a];
    });
    std::printf("  shape %s rows=%zu columns=%d total rel=%.3e\n", stage.c_str(), rows, columns,
                std::sqrt(total_error / total_norm));
    std::printf("  worst columns:");
    for (std::size_t i = 0; i < std::min<std::size_t>(5, order.size()); ++i) {
        const std::size_t column = order[i];
        std::printf(" #%zu=%.2e", column, std::sqrt(column_error[column] / column_norm[column]));
    }
    std::printf("\n  row blocks(64):");
    for (std::size_t block = 0; block < blocks; ++block) {
        if (block_norm[block] == 0.0) continue;
        std::printf(" [%zu]=%.2e", block * 64, std::sqrt(block_error[block] / block_norm[block]));
    }
    std::printf("\n");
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

// The FP64 stage references are stored as float32 (one rounding on write, <= 6e-8 relative) so
// every fixture file stays under the commit cap; the comparison is still done in double.
std::vector<float> promote_f32(const NpyArray& array) {
    if (array.dtype != NpyDtype::F32 || array.bytes.size() % 4 != 0) { return {}; }
    std::vector<float> out(array.bytes.size() / 4);
    std::memcpy(out.data(), array.bytes.data(), array.bytes.size());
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
        if (name == "merged") { return true; } // gated separately against the merged FP64 oracle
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

    // The real artifact stores the dense Text backbone and the output head split for tp 2, so the
    // tower runs beside both halves on the two cards (the tower itself is held whole by rank 0:
    // options.vision_rank). A tp 1 load of this artifact needs the whole 20.97 GB on one card.
    ExecutionContext execution(std::vector<int>{0, 1});
    const ScopedCurrentDevice scope(0);
    artifact::Reader reader(artifact);
    models::LoadOptions options{};
    options.vision      = true;
    options.tp          = 2;
    options.vision_rank = 0;
    auto plan           = ink::plan_load(reader, options);
    auto model          = ink::materialize_model(std::move(plan), execution);
    const auto& config  = model->config();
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

    exec::VisionEncoder encoder(*execution.dev[0], *model, *parameters.vision);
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
        fail(std::string("the tower encode threw: ") + error.what());
        return 1;
    }
    execution.primary().synchronize();

    // The manifest's recorded per-stage bases are the exact FP64 statistic the criterion uses; they
    // are re-derived from the committed reference files below (within 1e-6), so a stale or edited
    // value cannot silently widen the gate.
    nlohmann::json manifest;
    {
        std::ifstream manifest_stream(fixture_dir() + "manifest.json");
        if (!manifest_stream) {
            fail("manifest.json is unreachable");
            return 1;
        }
        manifest = nlohmann::json::parse(manifest_stream);
    }
    const auto& stage_acceptance = manifest.at("stage_acceptance").at("stages");

    for (const auto& stage : kStages) {
        const auto found = sink.captured.find(stage.stage);
        if (found == sink.captured.end()) {
            fail(std::string("the encoder never offered stage ") + stage.stage);
            continue;
        }
        // The NpzFile must outlive the member reference: at() returns a subobject of the
        // temporary, which statement-scope lifetime extension does not cover (a dangling read here
        // silently compared against a reused buffer).
        const NpzFile stage_file = read_npz(fixture_dir() + stage.file);
        const NpyArray& golden   = stage_file.at(stage.member);
        const NpzFile ref_file   = read_npz(fixture_dir() + stage.ref);
        const NpyArray& ref      = ref_file.at(stage.member);
        if (found->second.size() != golden.bytes.size() ||
            ref.bytes.size() != 2 * golden.bytes.size() || ref.shape != golden.shape) {
            fail(std::string("stage ") + stage.stage + " has " +
                 std::to_string(found->second.size()) + " bytes, the fixture has " +
                 std::to_string(golden.bytes.size()) + " and the FP64 reference " +
                 std::to_string(ref.bytes.size()) + " bytes");
            continue;
        }
        const std::vector<float> got   = promote_bf16(found->second);
        const std::vector<float> gold  = promote_bf16(golden.bytes);
        const std::vector<float> exact = promote_f32(ref);
        if (exact.size() != got.size()) {
            fail(std::string("stage ") + stage.stage + " FP64 reference is not float32");
            continue;
        }
        const double ours   = rel_l2(got, exact);
        const double oracle = rel_l2(gold, exact);
        const double parity = rel_l2(got, gold); // diagnostic: where the oracle's own bits sit
        const double recorded =
            stage_acceptance.at(stage.key).at("bf16_vs_fp64").at("rel_l2").get<double>();
        const double bound = stage_acceptance.at(stage.key).at("criterion_rel_l2").get<double>();
        if (!(std::abs(oracle - recorded) <= 1e-6) ||
            !(std::abs(bound - kStageBudget * recorded) <= 1e-9)) {
            fail(std::string("stage ") + stage.stage +
                 " manifest base is not the statistic its reference file carries");
            continue;
        }
        if (!(ours <= bound)) {
            fail(std::string("stage ") + stage.stage + " rel L2 to FP64 " + std::to_string(ours) +
                 " exceeds the accuracy bound " + std::to_string(bound));
            report_stage_error_shape(stage.stage, got, exact, stage.columns);
        } else {
            std::printf("stage %-14s vs FP64 %.3e (oracle %.3e, bound %.3e) | vs golden %.3e\n",
                        stage.stage, ours, oracle, bound, parity);
        }
    }

    if (const auto merged = sink.captured.find("merged"); merged != sink.captured.end()) {
        const NpzFile oracle_file = read_npz(fixture_dir() + "val6x6_merged_f64.npz");
        const NpyArray& oracle    = oracle_file.at("merged");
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
        std::printf(
            "vision encoder: %d stages within the FP64 accuracy bound, merged within the bound\n",
            kStageCount);
        return 0;
    }
    return 1;
}
