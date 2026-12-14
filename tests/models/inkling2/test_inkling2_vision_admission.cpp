// The M7 Vision admission and prefill-host math, CPU only (inkling2-vision-plan.md §2.5): the
// per-item token ceiling and its under-permission-only clamp, the decode pixel bound that keeps
// an over-cap image out of the decoder, the workspace plan the startup sizing builds from the
// ceiling (encode peak + the 256B-aligned handoff, the receiver rank's handoff-only plan), the
// chunk-cap walk that splits a prefill so one chunk carries at most one item's run start, the
// use-span selection from the reuse base (refused for a covered run and for a frontier inside a
// run until M7b's image-aware identity), the work the admission assessment prices (items and
// patch rows of the suffix), the plan prompt re-checks (payload, run and grid agreement, the
// registered and the configured ceiling), and the reuse eligibility of an image-bearing prompt.
// All pure host functions of program/vision_prefill.h, frontend/image.h and
// frontend/prepared_prompt.h on hand-built prompts: no Engine, no device. The GPU session itself
// (the lazy encode, the tp 2 handoff) is test_inkling2_vision_session.
#include "models/inkling2/config.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/program/vision_control.h"
#include "models/inkling2/program/vision_prefill.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace detail = ninfer::models::inkling2::detail;
using namespace ninfer::models::inkling2;
using ninfer::EngineOptions;
using frontend::VisionGrid;

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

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

// The packed geometry of grids in prompt order (`patch_begin` canonical, as the processor's
// payload is laid out).
std::vector<VisionItemGeometry> geometries(std::span<const VisionGrid> grids) {
    std::vector<VisionItemGeometry> out;
    std::uint64_t begin = 0;
    for (const VisionGrid& grid : grids) {
        out.push_back(VisionItemGeometry{
            .grid        = grid,
            .patch_begin = static_cast<std::uint32_t>(begin),
        });
        begin += frontend::patch_row_count(tower_config(), grid);
    }
    return out;
}

std::shared_ptr<const detail::VisionPromptPlan> prompt_plan(std::span<const VisionGrid> grids) {
    const std::vector<VisionItemGeometry> geometry = geometries(grids);
    return std::make_shared<const detail::VisionPromptPlan>(detail::VisionPromptPlan{
        .geometry = geometry,
        .plan     = plan_vision_control(geometry, tower_config()),
    });
}

// A three-image prompt (merged 4, 16 and 36 tokens at runs [10, 14), [100, 116) and [140, 176)
// of a 180-token prompt), payloads and ids included.
PreparedPromptData three_image_prompt() {
    PreparedPromptData prompt;
    prompt.image_placeholder_token = 7;
    prompt.token_ids.assign(180, 1);
    prompt.vision_items = {
        VisionItem{VisionGrid{1, 1, 4}, 10, 4},
        VisionItem{VisionGrid{1, 1, 16}, 100, 16},
        VisionItem{VisionGrid{1, 1, 36}, 140, 36},
    };
    for (const VisionItem& item : prompt.vision_items) {
        for (std::uint32_t i = 0; i < item.token_count; ++i) {
            prompt.token_ids[item.token_begin + i] = 7;
        }
        const std::size_t elements =
            static_cast<std::size_t>(frontend::patch_row_count(tower_config(), item.grid)) *
            frontend::patch_features(tower_config());
        prompt.media_payloads.push_back(std::make_unique<PreparedMediaPayload>(
            std::make_unique<std::uint16_t[]>(elements), elements));
    }
    return prompt;
}

void test_token_ceiling() {
    EngineOptions defaults;
    require(detail::vision_item_token_ceiling(defaults) == frontend::kMaximumVisionItemMergedTokens,
            "the default ceiling is the registered 4096");
    EngineOptions small;
    small.max_vision_tokens = 100;
    require(detail::vision_item_token_ceiling(small) == 100, "a smaller option applies verbatim");
    EngineOptions large;
    large.max_vision_tokens = 999999;
    require(detail::vision_item_token_ceiling(large) == frontend::kMaximumVisionItemMergedTokens,
            "a larger option clamps to the registered bound (under permission only)");
}

void test_pixel_bound() {
    // (ceil(sqrt(max_merged)) + 1)^2 * tile^2 (image.h): derive the tile from the bound at one
    // merged token ((1+1)^2 tiles) instead of hardcoding the geometry.
    const std::uint64_t one  = frontend::decoded_pixels_bound_within_cap(tower_config(), 1);
    const std::uint64_t tile = one / 4; // one tile squared
    require(tile != 0 && one == 4 * tile, "the bound at one merged token is a 2x2 tile");
    require(frontend::decoded_pixels_bound_within_cap(tower_config(), 4096) == 65ULL * 65 * tile,
            "the 4096 ceiling gives 65 tiles per side");
    require(frontend::decoded_pixels_bound_within_cap(tower_config(), 4097) == 66ULL * 66 * tile,
            "the first size past the cap already needs 66 tiles per side (ceil(64.008) + 1)");
    require(frontend::decoded_pixels_bound_within_cap(tower_config(), 4225) == 66ULL * 66 * tile,
            "the next square tightens nothing and grows one tile");
    require(frontend::decoded_pixels_bound_within_cap(tower_config(), 16384) == 129ULL * 129 * tile,
            "the flag maximum gives 129 tiles per side");
    // An image the ceiling accepts (at most `max_merged` tiles, resized to at most ceil-ceil) is
    // never excluded by the bound, and any resized image past ceil+1 tiles per side is.
    const std::uint64_t accepted = 64ULL * 64 * tile; // an exactly-capped square
    require(accepted <= frontend::decoded_pixels_bound_within_cap(tower_config(), 4096),
            "an exactly-capped image fits the bound");
    require(66ULL * 66 * tile > frontend::decoded_pixels_bound_within_cap(tower_config(), 4096),
            "the smallest resized image needing 4097 tiles is excluded by the bound");
}

void test_workspace_plan() {
    constexpr std::uint32_t merged         = 4096;
    constexpr std::int32_t hidden          = 2560;
    const std::size_t peak                 = 1234567; // an arbitrary encoder peak
    const detail::VisionWorkspacePlan plan = detail::plan_vision_workspace(hidden, merged, peak);
    const std::size_t rows                 = std::size_t(merged) * hidden * 2;
    require(plan.max_merged_tokens == merged, "the plan holds the ceiling's rows");
    require(plan.handoff_offset_bytes >= peak, "the handoff starts past the encode peak");
    require(plan.handoff_offset_bytes % 256 == 0, "the handoff is 256B aligned");
    require(plan.handoff_capacity_bytes == rows, "the handoff is one merged row per token");
    require(plan.capacity_bytes == plan.handoff_offset_bytes + rows,
            "the capacity covers both regions");
    const detail::VisionWorkspacePlan receiver = detail::receiver_vision_workspace(hidden, merged);
    require(receiver.handoff_offset_bytes == 0 && receiver.capacity_bytes == rows,
            "the receiver rank's region is the handoff alone");
    require(receiver.handoff_capacity_bytes == plan.handoff_capacity_bytes,
            "both ranks size the same handoff");
    // A peak ending off alignment gets headroom, never overlap.
    const detail::VisionWorkspacePlan jagged = detail::plan_vision_workspace(hidden, 1, 257);
    require(jagged.handoff_offset_bytes >= 257 && jagged.handoff_offset_bytes % 256 == 0,
            "the handoff never overlaps the peak and stays aligned");
}

void test_chunk_walk() {
    // Two runs [10, 26) and [100, 116) of a 200-token prompt, chunk 64: the run starts move the
    // boundaries, one item's start per chunk at most.
    const std::vector<detail::VisionUseSpan> uses{
        detail::VisionUseSpan{10, 26, 0, 0},
        detail::VisionUseSpan{100, 116, 1, 0},
    };
    const std::vector<detail::VisionUseSpan> none;
    require(detail::project_prefill_chunks(0, 200, 64, uses) == 4,
            "two runs make four chunks of a 200-token prompt at chunk 64");
    require(detail::project_prefill_chunks(0, 200, 64, none) == 4,
            "the plain walk is the ordinary rule");
    // A run straddling the nominal boundary: the chunk ends at the ordinary boundary (the active
    // run needs no earlier stop); the run splits across two chunks.
    const std::vector<detail::VisionUseSpan> straddle{detail::VisionUseSpan{60, 76, 0, 0}};
    require(detail::project_prefill_chunks(0, 100, 64, straddle) == 2,
            "a straddling run does not shorten the first chunk");
    // A run wholly inside one nominal chunk: one chunk still (the session encodes it mid-chunk).
    const std::vector<detail::VisionUseSpan> inside{detail::VisionUseSpan{30, 38, 0, 0}};
    require(detail::project_prefill_chunks(0, 50, 64, inside) == 1,
            "one run inside the nominal chunk keeps one chunk");
    // Two run starts inside one nominal chunk: the first chunk ends at the second start, so a
    // chunk never encodes two items.
    const std::vector<detail::VisionUseSpan> two{
        {detail::VisionUseSpan{5, 9, 0, 0}, detail::VisionUseSpan{20, 24, 1, 0}}};
    require(detail::project_prefill_chunks(0, 30, 64, two) == 2,
            "the second run start ends the first chunk early");
    // The reuse base skips whole chunks: with 100 reusable tokens the first run is already done.
    require(detail::project_prefill_chunks(100, 200, 64, uses) == 2,
            "the walk starts at the reuse base");
    require(detail::project_prefill_chunks(200, 200, 64, uses) == 0,
            "a fully reused suffix takes no chunk");
}

void test_use_spans() {
    const std::vector<VisionGrid> grids{VisionGrid{1, 1, 4}, VisionGrid{1, 1, 16},
                                        VisionGrid{1, 1, 36}};
    const auto plan                 = prompt_plan(grids);
    const PreparedPromptData prompt = three_image_prompt();
    // The root: all three items, the widest one prices the session extent.
    std::optional<detail::VisionPrefillPlan> root = detail::vision_uses(prompt, plan, 0);
    require(root.has_value() && root->uses.size() == 3 && root->max_merged_count == 36,
            "the root encodes every item and carries the widest");
    // A reuse base before the first run covers no image token: every item is still used (the
    // prefix holds no image, so no resident image state can be substituted).
    std::optional<detail::VisionPrefillPlan> early = detail::vision_uses(prompt, plan, 5);
    require(early.has_value() && early->uses.size() == 3 && early->uses[0].prepared_item_index == 0,
            "a reuse base before the first run keeps every item");
    // R1 (C3): a resume at 110 would skip the leading run on token ids alone - two images on the
    // same grid share the run, so the resident state may be another image's. Refused until M7b.
    require(!detail::vision_uses(prompt, plan, 110).has_value(),
            "a reuse base covering a run is not skipped on token equality");
    // A frontier strictly inside a run splits its cached and uncached columns: refused by name
    // (M7b owns whether a matching cached image can ever be accepted here).
    const auto refuses_frontier = [&](std::uint32_t base, const char* what) {
        try {
            (void)detail::vision_uses(prompt, plan, base);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("frontier falls inside an image placeholder run") ==
                std::string::npos) {
                std::fprintf(stderr, "FAIL: %s said: %s\n", what, error.what());
                ++failures;
            }
            return;
        }
        require(false, what);
    };
    refuses_frontier(11, "a reuse base strictly inside the first run is not refused by name");
    refuses_frontier(13, "a reuse base at the first run's last token is not refused by name");
    // A frontier inside a later run first meets an already covered image (the earlier run ends
    // before the base), so the covered-run rule returns no plan before the named refusal.
    require(!detail::vision_uses(prompt, plan, 105).has_value(),
            "a reuse base covering an earlier image returns no Vision plan");
    // A frontier at the first run's start reuses nothing of any image: root-equivalent.
    const auto at_start = detail::vision_uses(prompt, plan, 10);
    require(at_start.has_value() && at_start->uses.size() == 3 &&
                at_start->uses[0].prepared_item_index == 0,
            "a reuse base at the first run's start keeps every item");
    // A later run's start still leaves the earlier, now covered, run behind: refused.
    require(!detail::vision_uses(prompt, plan, 100).has_value(),
            "a reuse base at a later run's start would skip a covered image");
    // At the first run's end the covered run would be skipped: refused (same R1 rule).
    require(!detail::vision_uses(prompt, plan, 14).has_value(),
            "a reuse base at a covered run's end is refused");
    // Beyond the last run: nothing to encode.
    require(!detail::vision_uses(prompt, plan, 176).has_value(),
            "a suffix past the last run carries no Vision work");
    // The priced work of the root: three items, 16 + 64 + 144 patch rows.
    const auto root_work = detail::vision_prefill_work(prompt, tower_config(), root->uses);
    require(root_work.first == 3 && root_work.second == 224,
            "the admission prices items and patch rows of the suffix");
    const auto early_work = detail::vision_prefill_work(prompt, tower_config(), early->uses);
    require(early_work.first == 3 && early_work.second == 224,
            "the priced work before the first run carries every item");
}

void test_plan_prompt_validation() {
    // A well-formed prompt plans cleanly, and the geometry covers 4 + 16 + 36 merged rows.
    const PreparedPromptData good = three_image_prompt();
    const detail::VisionPromptPlan built =
        detail::plan_prompt_vision(good, tower_config(), frontend::kMaximumVisionItemMergedTokens);
    std::uint64_t merged = 0;
    for (const VisionItemPlan& item : built.plan.items) { merged += item.merged_count; }
    require(built.plan.items.size() == 3 && merged == 56, "the plan covers every item's run");
    const auto refuses = [&](const PreparedPromptData& prompt, const char* what) {
        try {
            (void)detail::plan_prompt_vision(prompt, tower_config(),
                                             frontend::kMaximumVisionItemMergedTokens);
        } catch (const std::invalid_argument&) { return; }
        require(false, what);
    };
    // A run length that disagrees with the item's grid: refused (the M5 layout and the media
    // carrier may not drift).
    PreparedPromptData wrong_run          = three_image_prompt();
    wrong_run.vision_items[0].token_count = 5;
    refuses(wrong_run, "a placeholder run disagreeing with the item geometry is not refused");
    // A placeholder run missing from the ids: refused by the run cross-check.
    PreparedPromptData missing_run = three_image_prompt();
    for (std::uint32_t i = 140; i < 176; ++i) { missing_run.token_ids[i] = 1; }
    refuses(missing_run, "a prompt whose runs do not cover every item is not refused");
    // A missing payload: refused.
    PreparedPromptData lacking = three_image_prompt();
    lacking.media_payloads.pop_back();
    refuses(lacking, "an item without its host payload is not refused at plan time");
    // A payload of the wrong row count: refused.
    PreparedPromptData short_payload = three_image_prompt();
    short_payload.media_payloads[1] =
        std::make_unique<PreparedMediaPayload>(std::make_unique<std::uint16_t[]>(8), 8);
    refuses(short_payload, "a payload that is not the grid's patch rows is not refused");
    // An over-cap item (more merged tokens than the registered 4096): refused before admission.
    PreparedPromptData huge;
    huge.image_placeholder_token = 7;
    huge.token_ids.assign(4227, 1);
    for (std::uint32_t i = 1; i <= 4225; ++i) { huge.token_ids[i] = 7; }
    huge.vision_items = {VisionItem{VisionGrid{1, 1, 4225}, 1, 4225}};
    huge.media_payloads.push_back(
        std::make_unique<PreparedMediaPayload>(std::make_unique<std::uint16_t[]>(1), 1));
    refuses(huge, "an over-cap item is not refused before admission");
    // I1: the Engine's configured ceiling (already clamped by vision_item_token_ceiling) is the
    // real workspace extent. A lowered --max-vision-tokens must refuse at planning/admission, not
    // pass planning and pricing and throw inside the transaction after the lane is occupied.
    const auto refuses_with_ceiling = [&](const PreparedPromptData& prompt, std::uint32_t ceiling,
                                          const char* what) {
        try {
            (void)detail::plan_prompt_vision(prompt, tower_config(), ceiling);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("configured per-item merged-token ceiling") ==
                std::string::npos) {
                std::fprintf(stderr, "FAIL: %s said: %s\n", what, error.what());
                ++failures;
            }
            return;
        }
        require(false, what);
    };
    refuses_with_ceiling(good, 35, "a configured ceiling below the widest item is not refused");
    require(detail::plan_prompt_vision(good, tower_config(), 36).plan.items.size() == 3,
            "a configured ceiling equal to the widest item is accepted");
    EngineOptions lowered;
    lowered.max_vision_tokens = 35;
    require(detail::vision_item_token_ceiling(lowered) == 35,
            "the configured ceiling is the option's clamped value");
    refuses_with_ceiling(good, detail::vision_item_token_ceiling(lowered),
                         "the clamped option ceiling is not what plan_prompt_vision enforces");
}

void test_reuse_eligibility() {
    // C3(a): an image-bearing prompt is not reuse-eligible until M7b widens the identity, even
    // when its tokens permit it; a text prompt keeps the identity's own answer.
    PreparedPromptData image_prompt = three_image_prompt();
    image_prompt.identity.reusable  = true;
    require(!image_prompt.reuse_eligible(), "an image-bearing prompt is not reuse-eligible");
    PreparedPromptData text_prompt;
    text_prompt.token_ids         = {1, 2, 3};
    text_prompt.identity.reusable = true;
    require(text_prompt.reuse_eligible(), "a reusable text prompt stays reuse-eligible");
    text_prompt.identity.reusable = false;
    require(!text_prompt.reuse_eligible(), "a token prompt without identity stays ineligible");
}

} // namespace

int main() {
    test_token_ceiling();
    test_pixel_bound();
    test_workspace_plan();
    test_chunk_walk();
    test_use_spans();
    test_plan_prompt_validation();
    test_reuse_eligibility();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
