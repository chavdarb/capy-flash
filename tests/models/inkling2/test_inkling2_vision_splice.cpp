// The Vision splice in Forward::embed (execution/forward.h VisualSplice, forward/visit.h): the
// merged tower rows replace the image placeholder columns after the embedding norm, written
// exactly as the tower produced them - they bypass embed_norm, which is the route the M0 goldens
// pin (tools/inkling2_vision/README.md answer (a)). The test runs one prefill block on a real
// artifact twice with a synthetic merged block: with no splice it is the ordinary text call, and
// with a splice every visual column of the "embed" tap equals the payload bits exactly and every
// other column equals the unspliced run bit for bit. Two unspliced runs first pin the comparison
// itself (the route is deterministic). CUDA device required; without an artifact it skips (77).
//
// The payload here is synthetic on purpose: this test qualifies the splice, not the tower, and
// text-only weights suffice. The tower's own numbers are test_inkling2_vision_encoder.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/load.h"
#include "models/inkling2/state/visit_state.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ink  = ninfer::models::inkling2;
namespace exec = ninfer::models::inkling2::execution;
using namespace ninfer;

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

// The head's "embed" point, copied to the host at capture (the run's stream is drained first).
class EmbedTap final : public exec::ForwardTap {
public:
    [[nodiscard]] bool wants(std::int32_t visit, std::string_view part) const override {
        return visit == kHeadTap && part == "embed";
    }

    void capture(std::int32_t visit, std::string_view part, const Tensor& value,
                 std::int32_t first_position, cudaStream_t stream) override {
        (void)visit;
        (void)part;
        (void)first_position;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bytes.resize(std::size_t(value.bytes()));
        CUDA_CHECK(cudaMemcpy(bytes.data(), value.data, bytes.size(), cudaMemcpyDeviceToHost));
        hidden = value.ne[0];
        width  = value.ne[1];
    }

    std::vector<std::uint8_t> bytes;
    std::int32_t hidden = 0;
    std::int32_t width  = 0;
};

// Deterministic pseudo-random BF16 bit patterns: the splice must copy them exactly, so no
// numeric meaning is needed (and no rounding on either side can "fix" a difference).
std::uint16_t payload_word(std::size_t index) {
    std::uint32_t x = static_cast<std::uint32_t>(index) * 2654435761U + 1013904223U;
    x ^= x >> 15U;
    x *= 2246822519U;
    x ^= x >> 13U;
    const auto word = static_cast<std::uint16_t>(x >> 16U);
    return (word & 0x7F80U) == 0x7F80U ? static_cast<std::uint16_t>(word & 0x7FFFU)
                                       : word; // no Inf/NaN
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--artifact") { artifact = argv[++i]; }
    }
    if (artifact.empty()) {
        std::printf("SKIP: supply --artifact (NINFER_TEST_INKLING2_SYNTH_ARTIFACT)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("SKIP: needs one CUDA device\n");
        return 77;
    }

    constexpr std::int32_t kTokens = 48;
    constexpr std::int32_t kVisual = 9;
    constexpr std::int32_t kColumn = 7; // the synthetic image's placeholder run: [7, 7+9)

    ExecutionContext execution(std::vector<int>{0});
    const ScopedCurrentDevice scope(0);
    artifact::Reader reader(artifact);
    models::LoadOptions options{};
    auto plan         = ink::plan_load(reader, options);
    auto model        = ink::materialize_model(std::move(plan), execution);
    const auto config = model->config().text;
    exec::Parameters parameters(*model, 0);

    ink::VisitStateLayout state_layout;
    {
        LayoutBuilder builder;
        state_layout = ink::plan_visit_state(builder, config, 256);
    }
    DeviceBuffer state_backing(state_layout.bytes);
    ink::VisitState state(DeviceSpan{state_backing.p, state_backing.bytes}, state_layout);

    std::array<exec::ForwardRank<WorkspaceArena>, 2> plan_ranks{};
    plan_ranks[0].config     = &config;
    plan_ranks[0].parameters = &parameters;
    plan_ranks[0].device     = 0;
    WorkspaceArena work(exec::forward_workspace_bytes(config, plan_ranks, 1, kTokens, 1));

    DeviceBuffer ids_mem(std::size_t(kTokens) * 4), positions_mem(std::size_t(kTokens) * 4);
    {
        std::vector<std::int32_t> ids, positions;
        ids.resize(std::size_t(kTokens));
        positions.resize(std::size_t(kTokens));
        for (std::int32_t t = 0; t < kTokens; ++t) {
            ids[std::size_t(t)]       = t; // small ids exist in every vocabulary
            positions[std::size_t(t)] = t;
        }
        CUDA_CHECK(cudaMemcpy(ids_mem.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(positions_mem.p, positions.data(), positions.size() * 4,
                              cudaMemcpyHostToDevice));
    }
    const Tensor ids(ids_mem.p, DType::I32, {kTokens});
    Tensor positions(positions_mem.p, DType::I32, {kTokens});

    // The synthetic merged block: BF16 [H, V] column-major (the tower output layout) and the
    // device column indices it replaces.
    const auto hidden = static_cast<std::int32_t>(config.hidden_size);
    std::vector<std::uint16_t> payload(std::size_t(hidden) * kVisual);
    for (std::size_t i = 0; i < payload.size(); ++i) { payload[i] = payload_word(i); }
    DeviceBuffer payload_mem(payload.size() * 2), columns_mem(std::size_t(kVisual) * 4);
    CUDA_CHECK(
        cudaMemcpy(payload_mem.p, payload.data(), payload.size() * 2, cudaMemcpyHostToDevice));
    {
        std::vector<std::int32_t> columns;
        columns.resize(std::size_t(kVisual));
        for (std::int32_t v = 0; v < kVisual; ++v) { columns[std::size_t(v)] = kColumn + v; }
        CUDA_CHECK(
            cudaMemcpy(columns_mem.p, columns.data(), columns.size() * 4, cudaMemcpyHostToDevice));
    }
    const exec::VisualSplice visual{
        .embeddings = {Tensor(payload_mem.p, DType::BF16, {hidden, kVisual}), {}},
        .columns    = {Tensor(columns_mem.p, DType::I32, {kVisual}), {}},
    };

    const auto run = [&](const exec::VisualSplice* splice, EmbedTap& tap) {
        state.reset(execution.primary().stream);
        CUDA_CHECK(cudaStreamSynchronize(execution.primary().stream));
        std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
        ranks[0].config     = &config;
        ranks[0].parameters = &parameters;
        ranks[0].work       = &work;
        ranks[0].stream     = execution.primary().stream;
        ranks[0].device     = 0;
        ranks[0].state      = &state;
        ranks[0].positions  = &positions;
        exec::Forward<WorkspaceArena> forward(config, ranks, 1, exec::ForwardCollectives{}, kTokens,
                                              1);
        forward.run({ids, ids}, exec::ForwardColumns{kTokens, 0, 0}, exec::ForwardLogits{}, &tap,
                    splice);
        execution.primary().synchronize();
    };

    EmbedTap plain, again, spliced;
    run(nullptr, plain);
    run(nullptr, again);
    run(&visual, spliced);

    if (plain.bytes != again.bytes || plain.width != kTokens || plain.hidden != hidden) {
        fail("the unspliced embed tap is not reproducible");
    }
    if (spliced.bytes.size() != plain.bytes.size() || spliced.hidden != hidden ||
        spliced.width != kTokens) {
        fail("the spliced embed tap has a different extent");
        return 1;
    }

    const auto column = [&](std::int32_t t) {
        return reinterpret_cast<const std::uint16_t*>(spliced.bytes.data()) +
               std::size_t(t) * std::size_t(hidden);
    };
    const auto plain_column = [&](std::int32_t t) {
        return reinterpret_cast<const std::uint16_t*>(plain.bytes.data()) +
               std::size_t(t) * std::size_t(hidden);
    };
    const auto* payload_rows = payload.data();
    for (std::int32_t v = 0; v < kVisual; ++v) {
        const std::int32_t t = kColumn + v;
        if (std::memcmp(column(t), payload_rows + std::size_t(v) * std::size_t(hidden),
                        std::size_t(hidden) * 2) != 0) {
            fail("column " + std::to_string(t) +
                 " is not the merged row exactly: the splice must bypass embed_norm");
        }
        if (std::memcmp(column(t), plain_column(t), std::size_t(hidden) * 2) == 0) {
            fail("column " + std::to_string(t) + " equals the embedding it replaced");
        }
    }
    for (std::int32_t t = 0; t < kTokens; ++t) {
        if (t >= kColumn && t < kColumn + kVisual) { continue; }
        if (std::memcmp(column(t), plain_column(t), std::size_t(hidden) * 2) != 0) {
            fail("column " + std::to_string(t) + " changed with the splice");
        }
    }

    if (failures == 0) {
        std::printf("vision splice: %d merged columns exact, %d text columns bit-identical\n",
                    kVisual, kTokens - kVisual);
        return 0;
    }
    return 1;
}
