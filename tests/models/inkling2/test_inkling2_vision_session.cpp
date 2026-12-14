// The M7 Vision prefill session on real tower weights (inkling2-vision-plan.md §2.5): the
// session's construction contract (workspace plan, use spans, built control tables and payload
// shapes), the lazy per-item encode through execution/vision.cpp, the tp 2 handoff of the merged
// rows to the receiving rank, the chunk walk that reuses an active item across a straddle, and
// the release of encoded host payloads through the real media carrier
// (frontend/prepared_prompt.h). Pure host half of the same contract (chunk projection, use-span
// selection, pricing, plan re-checks, ceiling clamp, workspace arithmetic) is
// test_inkling2_vision_admission (CPU only).
//
// EXPECTED RED on a GPU until the two pinned pending kernels land (the axial D=64 rope mode and
// the packed attention; see test_inkling2_vision_encoder.h header): the first encode of a real
// item throws "kernel pending" there, and this test reports that as a failure. Everything before
// the first encode - the construction matrix and the text-prefix chunk walk - is checked first.
// Without NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT the test skips (77).

#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/load.h"
#include "models/inkling2/program/vision_control.h"
#include "models/inkling2/program/vision_prefill.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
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

void refuses(const char* what, const std::function<void()>& build) {
    try {
        build();
    } catch (const std::invalid_argument&) { return; } catch (const std::logic_error&) {
        return;
    }
    fail(what);
}

// The chunk walk of one session, from the text prefix through both encodes (the same call
// sequence the Program's advance_prefill takes once prefill_chunk_limit has capped each chunk).
void walk_session(detail::VisionPrefillSession& session, ink::PreparedPromptData& prompt, int tp,
                  std::size_t hidden) {
    // The text prefix before the first run: a plain chunk, idempotent for the same position,
    // no device work, nothing encoded.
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
    const auto straddle = session.prepare_chunk(12, 2);
    if (straddle.control != first.control || straddle.run_begin != 10 || straddle.length != 2) {
        fail("the straddling chunk did not reuse the active item");
    }

    // Past the run: plain chunks again (the item's rows in the handoff are dead for the walk).
    const auto middle = session.prepare_chunk(14, 86);
    if (middle.length != 86 || middle.control != nullptr) {
        fail("the walk did not return to plain chunks after the run ended");
    }

    // Item 1's run [100, 116): encoded once, 16 merged rows on every rank.
    const auto second = session.prepare_chunk(100, 40);
    if (second.control == nullptr || second.run_begin != 100 || second.length != 40) {
        fail("the second item chunk did not name its run");
    }
    if (second.embeddings[0].ne[1] != 16) { fail("item 1 encoded a wrong number of merged rows"); }

    // The host payloads of both encoded items are released through the prompt; the merged-row
    // handoff peak is the widest item.
    session.release_encoded_payloads();
    if (prompt.media_payloads[0] != nullptr || prompt.media_payloads[1] != nullptr) {
        fail("release_encoded_payloads did not drop both encoded payloads");
    }
    if (session.active_handoff_bytes() != 16 * hidden * 2) {
        fail("the active handoff is not the widest item's merged rows");
    }
    if (session.elapsed_seconds() < 0.0) { fail("the encode timer is negative"); }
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
    const int tp          = devices >= 2 ? 2 : 1;
    const int vision_rank = tp == 2 ? 1 : 0; // tp 2: the second rank holds the tower

    ExecutionContext execution(std::vector<int>{0, 1});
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
        return 1;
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
    const auto prompt_plan =
        std::make_shared<const detail::VisionPromptPlan>(detail::plan_prompt_vision(prompt, tower));
    std::optional<detail::VisionPrefillPlan> suffix = detail::vision_uses(prompt, prompt_plan, 0);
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

    // ------------------------------------------------ construction contract (no device work)
    const auto tower_rank_binding = binding(vision_rank);
    refuses("a plan without built control tables is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        broken.control                   = nullptr;
        detail::VisionPrefillSession session(tower, tower_rank_binding, prompt, broken,
                                             handoff_peak);
    });
    refuses("an item wider than the workspace ceiling is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        broken.max_merged_count          = kCeiling + 1;
        detail::VisionPrefillSession session(tower, tower_rank_binding, prompt, broken,
                                             handoff_peak);
    });
    refuses("a workspace smaller than the plan is not refused", [&] {
        auto tight      = tower_rank_binding;
        tight.workspace = DeviceSpan{tight.workspace.data, tight.workspace.bytes - 1};
        detail::VisionPrefillSession session(tower, tight, prompt, *suffix, handoff_peak);
    });
    refuses("an unordered use-span list is not refused", [&] {
        detail::VisionPrefillPlan broken = *suffix;
        std::swap(broken.uses[0], broken.uses[1]);
        detail::VisionPrefillSession session(tower, tower_rank_binding, prompt, broken,
                                             handoff_peak);
    });
    refuses("a payload of the wrong row count is not refused", [&] {
        ink::PreparedPromptData wrong = prompt;
        wrong.media_payloads[1] =
            std::make_unique<ink::PreparedMediaPayload>(std::make_unique<std::uint16_t[]>(8), 8);
        detail::VisionPrefillSession session(tower, tower_rank_binding, wrong, *suffix,
                                             handoff_peak);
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
            walk_session(session, prompt, 2, hidden);
        } else {
            detail::VisionPrefillSession session(tower, binding(0), prompt, *suffix, handoff_peak);
            walk_session(session, prompt, 1, hidden);
        }
        if (handoff_peak != 16 * hidden * 2) {
            fail("the session did not record the handoff peak");
        }
    } catch (const std::exception& error) {
        fail(std::string("the Vision walk did not complete: ") + error.what());
    }

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
