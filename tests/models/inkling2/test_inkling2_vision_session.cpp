// The M7 Vision prefill session on real tower weights (inkling2-vision-plan.md §2.5): the
// session's construction contract (workspace plan, use spans, built control tables and payload
// shapes), the lazy per-item encode through execution/vision.cpp, the tp 2 handoff of the merged
// rows to the receiving rank, the chunk walk that reuses an active item across a straddle, and
// the release of encoded host payloads through the real media carrier
// (frontend/prepared_prompt.h), including the content digest's survival for the next turn's
// prefix identity. Pure host half of the same contract (chunk projection, use-span
// selection, pricing, plan re-checks, ceiling clamp, workspace arithmetic) is
// test_inkling2_vision_admission (CPU only).
//
// The test runs both tp 2 tower placements (`--vision-device 1` and `0`: the rank that holds the
// encoder), each with its own model, and compares the two rank copies of the merged rows after
// every encode. With one visible device it runs the real tp 1 path instead: one-device
// `ExecutionContext` (device 0 only) and a one-rank session, not a two-device context with
// `tp == 1` flags (CUDA_VISIBLE_DEVICES=0 exercises that path on this host). It also releases the
// encoded host payloads between chunks exactly as production's advance_prefill does, and then
// takes the straddling chunk of the same run: a session that re-encoded would read a released
// payload and fail with the named logic_error.
//
// The axial D=64 rope and D=64 packed-attention kernels and ops::linear's fused bias are in place
// (see test_inkling2_vision_encoder's header), so the first encode of a real item runs the full
// tower; a throw there is reported as a failure. Everything before the first encode - the
// construction matrix and the text-prefix chunk walk - is checked first.
// Without NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT the test skips (77).

#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/load.h"
#include "models/inkling2/program/vision_control.h"
#include "models/inkling2/program/vision_prefill.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ink    = ninfer::models::inkling2;
namespace detail = ninfer::models::inkling2::detail;
namespace exec   = ninfer::models::inkling2::execution;
using namespace ninfer;
using ink::frontend::VisionGrid;

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

// Every construction refusal is a named std::invalid_argument; a std::logic_error (an internal
// invariant, not a rejected input) must not pass for one.
void refuses(const char* what, const std::function<void()>& build) {
    try {
        build();
    } catch (const std::invalid_argument&) { return; } catch (const std::exception& error) {
        fail(std::string(what) + " threw a non-invalid_argument: " + error.what());
        return;
    }
    fail(what);
}

// The two rank copies of a chunk's merged rows: at tp 2 the session copies the encoder's handoff
// to the receiver, so both must hold the same bytes. The encoder's own numbers are
// test_inkling2_vision_encoder's golden gate; this comparison at least pins the handoff transport
// (and is where a future encoder-output tap would compare the rows themselves).
void check_handoffs(const detail::VisionChunk& chunk, ExecutionContext& execution, int tp,
                    std::size_t hidden) {
    if (tp != 2) { return; }
    if (chunk.embeddings[0].data == nullptr || chunk.embeddings[1].data == nullptr ||
        chunk.embeddings[0].ne[1] != chunk.embeddings[1].ne[1]) {
        fail("a tp 2 chunk does not carry both ranks' merged rows");
        return;
    }
    const auto rows  = static_cast<std::size_t>(chunk.embeddings[0].ne[1]);
    const auto bytes = rows * hidden * 2;
    std::vector<std::uint8_t> first(bytes), second(bytes);
    {
        const ScopedCurrentDevice scope(0);
        execution.dev[0]->synchronize();
        CUDA_CHECK(
            cudaMemcpy(first.data(), chunk.embeddings[0].data, bytes, cudaMemcpyDeviceToHost));
    }
    {
        const ScopedCurrentDevice scope(1);
        execution.dev[1]->synchronize();
        CUDA_CHECK(
            cudaMemcpy(second.data(), chunk.embeddings[1].data, bytes, cudaMemcpyDeviceToHost));
    }
    if (first != second) { fail("the tp 2 rank handoff copies differ"); }
}

// The chunk walk of one session, from the text prefix through both encodes (the same call
// sequence the Program's advance_prefill takes once prefill_chunk_limit has capped each chunk),
// with production's payload release after every chunk.
void walk_session(detail::VisionPrefillSession& session, ink::PreparedPromptData& prompt,
                  ExecutionContext& execution, int tp, std::size_t hidden) {
    // The text prefix before the first run: a plain chunk, idempotent for the same position,
    // no session work, nothing encoded.
    const auto text = session.prepare_chunk(0, 10);
    if (text.length != 10 || text.control != nullptr) {
        fail("prepare_chunk(0, 10) did not return the plain chunk before the first run");
    }
    const auto again = session.prepare_chunk(0, 10);
    if (again.length != 10 || again.control != nullptr) {
        fail("prepare_chunk is not idempotent for the same position");
    }

    // Item 0's run [10, 14): the first chunk reaching the run encodes it; the rows straddle the
    // next boundary and the follow-up chunk reuses the active item without a second encode.
    const auto first = session.prepare_chunk(10, 2);
    if (first.control == nullptr || first.run_begin != 10 || first.length != 2) {
        fail("the first item chunk did not name its run");
    }
    if (first.embeddings[0].ne[1] != 4) { fail("item 0 encoded a wrong number of merged rows"); }
    if ((tp == 2) != (first.embeddings[1].data != nullptr)) {
        fail("the tp mode and the per-rank merged rows disagree");
    }
    check_handoffs(first, execution, tp, hidden);

    // Production releases a chunk's encoded payloads once its forward consumed the handoff, then
    // prepares the straddling chunk: the active item's rows must come from the handoff, never
    // from the released payload (a re-encode throws the named logic_error).
    session.release_encoded_payloads();
    if (prompt.media_payloads[0] != nullptr) {
        fail("release_encoded_payloads did not drop item 0 after its chunk");
    }
    const auto straddle = session.prepare_chunk(12, 2);
    if (straddle.control != first.control || straddle.run_begin != 10 || straddle.length != 2) {
        fail("the straddling chunk did not reuse the active item after the payload release");
    }
    if (straddle.embeddings[0].ne[1] != 4) {
        fail("the straddling chunk lost the active item's merged rows");
    }
    check_handoffs(straddle, execution, tp, hidden);
    session.release_encoded_payloads(); // idempotent: nothing pending

    // Past the run: plain chunks again (the item's rows in the handoff are dead for the walk).
    const auto middle = session.prepare_chunk(14, 86);
    if (middle.length != 86 || middle.control != nullptr) {
        fail("the walk did not return to plain chunks after the run ended");
    }

    // Item 1's run [100, 116): its payload is untouched and it is encoded once, 16 merged rows on
    // every rank.
    const auto second = session.prepare_chunk(100, 40);
    if (second.control == nullptr || second.run_begin != 100 || second.length != 40) {
        fail("the second item chunk did not name its run");
    }
    if (second.embeddings[0].ne[1] != 16) { fail("item 1 encoded a wrong number of merged rows"); }
    check_handoffs(second, execution, tp, hidden);
    session.release_encoded_payloads();
    if (prompt.media_payloads[1] != nullptr) {
        fail("release_encoded_payloads did not drop item 1 after its chunk");
    }

    // A further chunk of item 1's run reuses its rows with its payload already released.
    const auto within = session.prepare_chunk(110, 6);
    if (within.control != second.control || within.run_begin != 100 || within.length != 6) {
        fail("a later chunk of the second run did not reuse the active item");
    }
    check_handoffs(within, execution, tp, hidden);

    if (session.active_handoff_bytes() != 16 * hidden * 2) {
        fail("the active handoff is not the widest item's merged rows");
    }
    // The item timers are read once the tower has completed: production reads them after the
    // prefill call, whose run() drains every rank's stream.
    for (int rank = 0; rank < tp; ++rank) {
        const ScopedCurrentDevice scope(rank);
        execution.dev[static_cast<std::size_t>(rank)]->synchronize();
    }
    if (session.elapsed_seconds() < 0.0) { fail("the encode timer is negative"); }
}

// One full placement: the model and session of one tp configuration, with `vision_rank` holding
// the tower (0 at tp 1).
int run_placement(const std::string& artifact, int tp, int vision_rank) {
    const int before = failures;
    // tp 2 opens both cards; tp 1 is a genuine one-device execution (device 0 is the only one).
    ExecutionContext execution(tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0});
    artifact::Reader reader(artifact);
    models::LoadOptions options{};
    options.vision      = true;
    options.tp          = tp;
    options.vision_rank = vision_rank;
    auto plan           = ink::plan_load(reader, options);
    auto model          = ink::materialize_model(std::move(plan), execution);
    const auto& config  = model->config();
    if (!config.vision) {
        fail("the artifact has no vision component: reconvert with the vision component");
        return failures - before;
    }
    const ink::VisionConfig& tower = *config.vision;

    std::vector<std::unique_ptr<exec::Parameters>> parameters;
    std::unique_ptr<exec::VisionEncoder> encoder;
    for (int rank = 0; rank < tp; ++rank) {
        const ScopedCurrentDevice scope(rank);
        parameters.push_back(std::make_unique<exec::Parameters>(*model, rank));
        if (rank == vision_rank) {
            if (!parameters.back()->vision) {
                fail("the encoding rank holds no Vision tower despite --vision");
                return 1;
            }
            encoder = std::make_unique<exec::VisionEncoder>(*execution.dev[rank], *model,
                                                            *parameters.back()->vision);
        }
    }

    // The prompt and its plan, through the same host path the Program takes (plan_prompt_vision
    // at plan time, vision_uses at admission, build_vision_control at the transaction).
    ink::PreparedPromptData prompt;
    prompt.image_placeholder_token = 7;
    prompt.token_ids.assign(140, 1);
    prompt.vision_items = {
        ink::VisionItem{VisionGrid{1, 2, 2}, 10, 4},
        ink::VisionItem{VisionGrid{1, 4, 4}, 100, 16},
    };
    for (const ink::VisionItem& item : prompt.vision_items) {
        for (std::uint32_t i = 0; i < item.token_count; ++i) {
            prompt.token_ids[item.token_begin + i] = 7;
        }
        const std::size_t elements = std::size_t(ink::frontend::patch_row_count(tower, item.grid)) *
                                     ink::frontend::patch_features(tower);
        prompt.media_payloads.push_back(std::make_unique<ink::PreparedMediaPayload>(
            std::make_unique<std::uint16_t[]>(elements), elements));
    }
    prompt.compute_vision_content_digests();
    const std::vector<ink::VisionItem> sealed_images = prompt.vision_items;
    const auto prompt_plan = std::make_shared<const detail::VisionPromptPlan>(
        detail::plan_prompt_vision(prompt, tower, ink::frontend::kMaximumVisionItemMergedTokens));
    std::optional<detail::VisionPrefillPlan> suffix =
        detail::vision_uses(prompt, prompt_plan, 0, {});
    if (!suffix) {
        fail("the two-image prompt has no Vision work");
        return 1;
    }
    suffix->control = std::make_shared<const ink::VisionControl>(
        ink::build_vision_control(prompt_plan->geometry, prompt_plan->plan, 0));
    for (detail::VisionUseSpan& use : suffix->uses) { use.control_index = use.prepared_item_index; }

    // The startup workspace of each rank, sized for the widest item of this prompt (16 merged
    // tokens): the encoding rank's region is the encode peak plus the handoff, the receiving
    // rank's the handoff alone.
    constexpr std::uint32_t kCeiling = 16;
    const std::size_t peak           = [&] {
        const ScopedCurrentDevice scope(vision_rank);
        return exec::VisionEncoder::workspace_bytes(
            tower, *parameters[static_cast<std::size_t>(vision_rank)]->vision, kCeiling);
    }();
    const detail::VisionWorkspacePlan encoder_plan = detail::plan_vision_workspace(
        static_cast<std::int32_t>(tower.text_hidden_size), kCeiling, peak);
    const detail::VisionWorkspacePlan receiver_plan = detail::receiver_vision_workspace(
        static_cast<std::int32_t>(tower.text_hidden_size), kCeiling);
    std::vector<std::unique_ptr<DeviceBuffer>> workspaces;
    for (int rank = 0; rank < tp; ++rank) {
        const ScopedCurrentDevice scope(rank);
        const auto& planned = rank == vision_rank ? encoder_plan : receiver_plan;
        workspaces.push_back(std::make_unique<DeviceBuffer>(planned.capacity_bytes));
    }
    const auto binding = [&](int rank) {
        const auto& planned = rank == vision_rank ? encoder_plan : receiver_plan;
        return detail::VisionRank{
            .device    = &execution.dev[static_cast<std::size_t>(rank)].value(),
            .workspace = DeviceSpan{workspaces[static_cast<std::size_t>(rank)]->p,
                                    workspaces[static_cast<std::size_t>(rank)]->bytes},
            .plan      = &planned,
            .encoder   = rank == vision_rank ? encoder.get() : nullptr,
        };
    };
    std::size_t handoff_peak = 0;

    // ------------------------------------------------ construction contract (no encode: only the
    // session's per-device completion events are created; no tower kernel runs)
    const auto encoder_binding = binding(vision_rank);
    refuses("a plan without built control tables is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        broken.control                   = nullptr;
        detail::VisionPrefillSession session(tower, encoder_binding, prompt, broken, handoff_peak);
    });
    refuses("an item wider than the workspace ceiling is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        broken.max_merged_count          = kCeiling + 1;
        detail::VisionPrefillSession session(tower, encoder_binding, prompt, broken, handoff_peak);
    });
    refuses("a workspace smaller than the plan is not refused", [&] {
        auto tight      = encoder_binding;
        tight.workspace = DeviceSpan{tight.workspace.data, tight.workspace.bytes - 1};
        detail::VisionPrefillSession session(tower, tight, prompt, *suffix, handoff_peak);
    });
    refuses("an unordered use-span list is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        std::swap(broken.uses[0], broken.uses[1]);
        detail::VisionPrefillSession session(tower, encoder_binding, prompt, broken, handoff_peak);
    });
    refuses("a payload of the wrong row count is not refused", [&] {
        ink::PreparedPromptData wrong = prompt;
        wrong.media_payloads[1] =
            std::make_unique<ink::PreparedMediaPayload>(std::make_unique<std::uint16_t[]>(8), 8);
        detail::VisionPrefillSession session(tower, encoder_binding, wrong, *suffix, handoff_peak);
    });
    if (tp == 2) {
        refuses("a receiving rank without its handoff is not refused", [&] {
            auto tight      = binding(1 - vision_rank);
            tight.workspace = DeviceSpan{tight.workspace.data, tight.workspace.bytes - 1};
            detail::VisionPrefillSession session(tower, binding(0), tight, vision_rank, prompt,
                                                 *suffix, handoff_peak);
        });
    }

    // ------------------------------------------------ the walk and the first encode
    const std::size_t hidden = tower.text_hidden_size;
    try {
        if (tp == 2) {
            detail::VisionPrefillSession session(tower, binding(0), binding(1), vision_rank, prompt,
                                                 *suffix, handoff_peak);
            walk_session(session, prompt, execution, 2, hidden);
        } else {
            detail::VisionPrefillSession session(tower, binding(0), prompt, *suffix, handoff_peak);
            walk_session(session, prompt, execution, 1, hidden);
        }
        if (handoff_peak != 16 * hidden * 2) {
            fail("the session did not record the handoff peak");
        }
        // Production released both items' payloads during the walk; their content records and the
        // prompt's reuse eligibility must survive it for the next turn's identity check.
        for (std::size_t i = 0; i < sealed_images.size(); ++i) {
            if (!ink::same_vision_identity(sealed_images[i], prompt.vision_items[i])) {
                fail("a released payload changed the retained image identity");
            }
        }
        if (!prompt.reuse_eligible()) {
            fail("releasing the encoded payloads made the image prompt ineligible for reuse");
        }
    } catch (const std::exception& error) {
        fail(std::string("the Vision walk did not complete: ") + error.what());
    }

    std::printf("%s placement --vision-device %d: %s\n", tp == 2 ? "tp 2" : "tp 1", vision_rank,
                failures != before ? "FAIL" : "ok");
    return failures - before;
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--artifact") { artifact = argv[++i]; }
    }
    if (artifact.empty()) {
        std::printf("SKIP: supply --artifact (NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("SKIP: needs a CUDA device\n");
        return 77;
    }
    // Both tp 2 placements of --vision-device, then tp 1 on a single-device host.
    int failures = 0;
    if (devices >= 2) {
        failures += run_placement(artifact, 2, 1);
        failures += run_placement(artifact, 2, 0);
    } else {
        failures += run_placement(artifact, 1, 0);
    }
    return failures != 0 ? 1 : 0;
}
