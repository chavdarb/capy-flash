// The Vision splice in Forward::embed (execution/forward.h VisualSplice, forward/visit.h): the
// merged tower rows replace the image placeholder columns after the embedding norm, written
// exactly as the tower produced them - they bypass embed_norm, which is the route the M0 goldens
// pin (tools/inkling2_vision/README.md answer (a)). The test runs one prefill block on a real
// artifact with a synthetic merged block: with no splice it is the ordinary text call, and with a
// splice every visual column of the "embed" tap equals the payload bits exactly and every other
// column equals the unspliced run bit for bit. Two unspliced runs first pin the comparison itself
// (the route is deterministic).
//
// A straddling image run (M7 review C2) is the second half: the same full handoff is spliced with
// source row offset 0 and with offset > 0, and the offset case must equal the contiguous reference
// (the same rows staged into a narrow source, offset 0) byte for byte, while the offset-0 control
// differs (a mutation control for an implementation that ignored the offset). The chunk walk that
// produces such a partial run through VisionPrefillSession::prepare_chunk is covered by
// test_inkling2_vision_session on the same artifact. CUDA device required; without an artifact it
// skips (77).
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

#include <algorithm>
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
// numeric meaning is needed (and no rounding on either side can "fix" a difference). The exponent
// is pinned to a moderate hidden-state magnitude (0x3d00: [1/32, 1/16)) so the downstream text
// forward is not driven to extremes: an arbitrary-exponent payload made the synthetic model's MoE
// route trap (a pre-existing kernel robustness issue, not this Op's copy path, and outside the
// splice's scope), while the exact-copy checks are independent of magnitude.
std::uint16_t payload_word(std::size_t index) {
    std::uint32_t x = static_cast<std::uint32_t>(index) * 2654435761U + 1013904223U;
    x ^= x >> 15U;
    x *= 2246822519U;
    x ^= x >> 13U;
    return static_cast<std::uint16_t>(0x3d00U | ((x >> 16U) & 0x007FU));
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

    // A chunk that covers only part of the run: prompt tokens [kChunkBegin, kChunkBegin + 3) are
    // run rows [kOffset, kOffset + 3), at chunk-relative columns 0..2. The full handoff is passed
    // and the source row offset selects those rows in place (the straddle of C2); the contiguous
    // reference stages the same rows into a narrow source and splices it with offset 0.
    constexpr std::int32_t kCopied     = 3;
    constexpr std::int32_t kOffset     = 3;
    constexpr std::int32_t kChunkBegin = kColumn + kOffset;
    static_assert(kChunkBegin + kCopied <= kColumn + kVisual);
    std::vector<std::int32_t> chunk_columns(static_cast<std::size_t>(kCopied));
    for (std::int32_t v = 0; v < kCopied; ++v) { chunk_columns[std::size_t(v)] = v; }
    DeviceBuffer chunk_columns_mem(chunk_columns.size() * 4);
    CUDA_CHECK(cudaMemcpy(chunk_columns_mem.p, chunk_columns.data(), chunk_columns.size() * 4,
                          cudaMemcpyHostToDevice));
    std::vector<std::uint16_t> staged(static_cast<std::size_t>(hidden) * kCopied);
    for (std::int32_t v = 0; v < kCopied; ++v) {
        std::copy_n(payload.data() +
                        static_cast<std::size_t>(kOffset + v) * static_cast<std::size_t>(hidden),
                    hidden,
                    staged.data() + static_cast<std::size_t>(v) * static_cast<std::size_t>(hidden));
    }
    DeviceBuffer staged_mem(staged.size() * 2);
    CUDA_CHECK(cudaMemcpy(staged_mem.p, staged.data(), staged.size() * 2, cudaMemcpyHostToDevice));

    const Tensor handoff(payload_mem.p, DType::BF16, {hidden, kVisual});
    const Tensor full_columns(columns_mem.p, DType::I32, {kVisual});
    const Tensor partial_columns(chunk_columns_mem.p, DType::I32, {kCopied});
    const Tensor staged_rows(staged_mem.p, DType::BF16, {hidden, kCopied});
    const exec::VisualSplice full{
        .embeddings = {handoff, {}},
        .columns    = {full_columns, {}},
        .row_offset = 0,
    };
    const exec::VisualSplice partial{
        .embeddings = {handoff, {}},
        .columns    = {partial_columns, {}},
        .row_offset = kOffset,
    };
    const exec::VisualSplice partial_head{
        .embeddings = {handoff, {}},
        .columns    = {partial_columns, {}},
        .row_offset = 0,
    };
    const exec::VisualSplice contiguous_reference{
        .embeddings = {staged_rows, {}},
        .columns    = {partial_columns, {}},
        .row_offset = 0,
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

    EmbedTap plain, again, spliced, partial_tap, head_tap, reference_tap;
    run(nullptr, plain);
    run(nullptr, again);
    run(&full, spliced);
    run(&partial, partial_tap);
    run(&partial_head, head_tap);
    run(&contiguous_reference, reference_tap);

    if (plain.bytes != again.bytes || plain.width != kTokens || plain.hidden != hidden) {
        fail("the unspliced embed tap is not reproducible");
    }
    for (const EmbedTap* tap : {&spliced, &partial_tap, &head_tap, &reference_tap}) {
        if (tap->bytes.size() != plain.bytes.size() || tap->hidden != hidden ||
            tap->width != kTokens) {
            fail("a spliced embed tap has a different extent");
            return 1;
        }
    }

    const auto column_of = [&](const EmbedTap& tap, std::int32_t t) {
        return reinterpret_cast<const std::uint16_t*>(tap.bytes.data()) +
               std::size_t(t) * std::size_t(hidden);
    };
    const auto row_of = [&](const std::vector<std::uint16_t>& rows, std::int32_t v) {
        return rows.data() + std::size_t(v) * std::size_t(hidden);
    };
    const auto matches = [&](const std::uint16_t* got, const std::uint16_t* want) {
        return std::memcmp(got, want, std::size_t(hidden) * 2) == 0;
    };

    // The whole run at offset 0: every merged column is its payload row exactly (bypassing
    // embed_norm) and every other column is the unspliced result.
    for (std::int32_t v = 0; v < kVisual; ++v) {
        const std::int32_t t = kColumn + v;
        if (!matches(column_of(spliced, t), row_of(payload, v))) {
            fail("column " + std::to_string(t) +
                 " is not the merged row exactly: the splice must bypass embed_norm");
        }
        if (matches(column_of(spliced, t), column_of(plain, t))) {
            fail("column " + std::to_string(t) + " equals the embedding it replaced");
        }
    }
    for (std::int32_t t = 0; t < kTokens; ++t) {
        if (t >= kColumn && t < kColumn + kVisual) { continue; }
        if (!matches(column_of(spliced, t), column_of(plain, t))) {
            fail("column " + std::to_string(t) + " changed with the full splice");
        }
    }

    // The partial run at offset > 0: the copied chunk columns are run rows [offset, offset+3),
    // not the handoff's first rows.
    for (std::int32_t v = 0; v < kCopied; ++v) {
        const std::int32_t t = v;
        if (!matches(column_of(partial_tap, t), row_of(payload, kOffset + v))) {
            fail("partial-splice column " + std::to_string(t) + " is not handoff row " +
                 std::to_string(kOffset + v));
        }
        if (!matches(column_of(head_tap, t), row_of(payload, v))) {
            fail("offset-0 control column " + std::to_string(t) + " is not handoff row " +
                 std::to_string(v));
        }
        // Mutation control: a splice that ignored the row offset would equal the head rows.
        if (matches(column_of(partial_tap, t), column_of(head_tap, t))) {
            fail("partial-splice column " + std::to_string(t) +
                 " is the offset-0 control's: the row offset was ignored");
        }
        if (!matches(column_of(partial_tap, t), row_of(staged, v))) {
            fail("partial-splice column " + std::to_string(t) +
                 " is not the staged contiguous reference's row");
        }
    }
    // The contiguous reference (the same rows staged into a narrow source, offset 0) must be
    // byte-identical to the in-place offset splice.
    if (partial_tap.bytes != reference_tap.bytes) {
        fail("the source row offset splice and its contiguous reference differ");
    }
    for (std::int32_t t = 0; t < kTokens; ++t) {
        if (t < kCopied) { continue; }
        if (!matches(column_of(partial_tap, t), column_of(plain, t))) {
            fail("column " + std::to_string(t) + " changed with the partial splice");
        }
    }

    if (failures == 0) {
        std::printf("vision splice: %d merged columns exact and %d text columns bit-identical; "
                    "partial run rows [%d, %d) in place == the contiguous reference\n",
                    kVisual, kTokens - kVisual, kOffset, kOffset + kCopied);
        return 0;
    }
    return 1;
}
