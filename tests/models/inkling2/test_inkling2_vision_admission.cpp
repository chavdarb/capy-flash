// The M7 Vision admission and prefill-host math, CPU only (inkling2-vision-plan.md §2.5): the
// per-item token ceiling and its under-permission-only clamp, the decode pixel bound that keeps
// an over-cap image out of the decoder, the workspace plan the startup sizing builds from the
// ceiling (encode peak + the 256B-aligned handoff, the receiver rank's handoff-only plan), the
// chunk-cap walk that splits a prefill so one chunk carries at most one item's run start, the
// use-span selection from the reuse base (a covered run is skipped only for the same image
// identity, a different image is a defensive refusal and a frontier inside a run is refused by
// name), the work the admission assessment prices (items and patch rows of the suffix), the plan
// prompt re-checks (payload, run and grid agreement, the registered and the configured ceiling),
// the image content digest and its retention after payload release, the image-aware prefix digest
// chain (text-only values unchanged) and the reuse eligibility of an image-bearing prompt.
// All pure host functions of program/vision_prefill.h, frontend/image.h,
// frontend/prepared_prompt.h and the prefix-digest chain on hand-built prompts: no Engine, no
// device. The GPU session itself (the lazy encode, the tp 2 handoff) is
// test_inkling2_vision_session.
#include "models/inkling2/config.h"
#include "models/inkling2/frontend/digest.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/program/program_impl.h"
#include "models/inkling2/program/vision_control.h"
#include "models/inkling2/program/vision_prefill.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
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

// Every patch value of item `index` becomes `value`, then the prompt's content digests are sealed
// from the payloads with the production helper.
PreparedPromptData three_image_prompt(std::uint16_t value) {
    PreparedPromptData prompt = three_image_prompt();
    for (std::size_t index = 0; index < prompt.media_payloads.size(); ++index) {
        auto& payload = *prompt.media_payloads[index];
        std::fill_n(payload.patches.get(), payload.patch_elements,
                    static_cast<std::uint16_t>(value + index));
    }
    prompt.compute_vision_content_digests();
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
    const auto plan                        = prompt_plan(grids);
    const PreparedPromptData prompt        = three_image_prompt(11);
    const std::vector<VisionItem> resident = prompt.vision_items;
    // The root: all three items, the widest one prices the session extent.
    std::optional<detail::VisionPrefillPlan> root = detail::vision_uses(prompt, plan, 0, {});
    require(root.has_value() && root->uses.size() == 3 && root->max_merged_count == 36,
            "the root encodes every item and carries the widest");
    // A reuse base before the first run covers no image token: every item is still used even
    // though the resident record would match the first image.
    std::optional<detail::VisionPrefillPlan> early = detail::vision_uses(prompt, plan, 5, resident);
    require(early.has_value() && early->uses.size() == 3 && early->uses[0].prepared_item_index == 0,
            "a reuse base before the first run keeps every item");
    // At a covered run's end the same image is skipped: only the later runs remain.
    const auto first_covered = detail::vision_uses(prompt, plan, 14, resident);
    require(first_covered.has_value() && first_covered->uses.size() == 2 &&
                first_covered->uses[0].prepared_item_index == 1 &&
                first_covered->uses[1].prepared_item_index == 2,
            "a covered run with the same image is skipped");
    const auto two_covered = detail::vision_uses(prompt, plan, 116, resident);
    require(two_covered.has_value() && two_covered->uses.size() == 1 &&
                two_covered->uses[0].prepared_item_index == 2,
            "two covered runs with the same image are skipped");
    // At a later run's start the earlier covered run is skipped, the later one is used.
    const auto at_second_start = detail::vision_uses(prompt, plan, 100, resident);
    require(at_second_start.has_value() && at_second_start->uses.size() == 2 &&
                at_second_start->uses[0].prepared_item_index == 1,
            "a reuse base at a later run's start skips only the covered image");
    // A frontier at the first run's start reuses nothing of any image: root-equivalent.
    const auto at_start = detail::vision_uses(prompt, plan, 10, resident);
    require(at_start.has_value() && at_start->uses.size() == 3 &&
                at_start->uses[0].prepared_item_index == 0,
            "a reuse base at the first run's start keeps every item");
    // Beyond the last run: nothing to encode.
    require(!detail::vision_uses(prompt, plan, 176, resident).has_value(),
            "a suffix past the last run carries no Vision work");
    // A frontier strictly inside a run splits its cached and uncached columns: refused by name,
    // for the first run and for a later one after its earlier covered run was skipped.
    const auto refuses_frontier = [&](std::uint32_t base, const char* what) {
        try {
            (void)detail::vision_uses(prompt, plan, base, resident);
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
    refuses_frontier(105, "a reuse base inside a later run is not refused by name");
    refuses_frontier(110, "a reuse base inside a later run is not refused by name");
    // A covered run whose content digest differs is a defensive refusal, not a token-only skip:
    // admission refuses the base before this point, so reaching it is an invariant violation.
    std::vector<VisionItem> different_digest = resident;
    different_digest[0].content_digest     = three_image_prompt(99).vision_items[0].content_digest;
    std::vector<VisionItem> different_grid = resident;
    different_grid[1].grid.width += 1;
    std::vector<VisionItem> different_span = resident;
    different_span[2].token_begin += 1;
    const auto refuses_identity = [&](std::vector<VisionItem> records, std::uint32_t base,
                                      const char* what) {
        try {
            (void)detail::vision_uses(prompt, plan, base, records);
        } catch (const std::logic_error&) { return; } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL: %s threw an unexpected type: %s\n", what, error.what());
            ++failures;
            return;
        }
        require(false, what);
    };
    refuses_identity(different_digest, 14, "a covered run with a different digest is skipped");
    refuses_identity(different_grid, 116, "a covered run with a different grid is skipped");
    refuses_identity(different_span, 176, "a covered run with a different span is skipped");
    std::vector<VisionItem> absent = resident;
    absent[0].content_digest.reset();
    refuses_identity(absent, 14, "a covered run without a content digest is skipped");
    // Admission's image comparison: the same records match at every covered frontier, a different
    // digest/grid/span never matches a covered run, and a run starting at the frontier is not
    // covered yet.
    require(detail::vision_prefix_admits(prompt, resident, 14),
            "the same covered image record is not admitted");
    require(detail::vision_prefix_admits(prompt, resident, 176),
            "all covered image records are not admitted");
    require(detail::vision_prefix_admits(prompt, different_digest, 10),
            "an image starting at the frontier was compared as covered");
    require(!detail::vision_prefix_admits(prompt, different_digest, 14),
            "a different covered image digest is admitted");
    require(!detail::vision_prefix_admits(prompt, different_grid, 116),
            "a different covered image grid is admitted");
    require(!detail::vision_prefix_admits(prompt, different_span, 176),
            "a different covered image span is admitted");
    require(!detail::vision_prefix_admits(prompt, {}, 14),
            "a covered image with no resident record is admitted");
    // Token ids alone cannot say whether a placeholder run holds image columns: a prompt that
    // covers the run but carries no image record (prepare_tokens) never reuses an image resident,
    // and a resident image the prompt does not describe is refused too.
    PreparedPromptData tokens_only = prompt;
    tokens_only.vision_items.clear();
    tokens_only.media_payloads.clear();
    require(!detail::vision_prefix_admits(tokens_only, resident, 14),
            "a token-level prompt reused an image-bearing resident");
    require(detail::vision_prefix_admits(tokens_only, {}, 14),
            "a token-level prompt was refused against a text resident");
    // A frontier inside a run is refused here, before vision_uses's named refusal, so a probe of an
    // unusable base never throws. An identical record does not help: the session encodes whole
    // items, so a run split between cached and new columns is not expressible.
    require(!detail::vision_prefix_admits(prompt, resident, 11),
            "a frontier inside a run is admitted with matching records");
    require(!detail::vision_prefix_admits(prompt, resident, 105),
            "a frontier inside a later run is admitted after covered ones");
    // The priced work of the root: three items, 16 + 64 + 144 patch rows.
    const auto root_work = detail::vision_prefill_work(prompt, tower_config(), root->uses);
    require(root_work.first == 3 && root_work.second == 224,
            "the admission prices items and patch rows of the suffix");
    const auto early_work = detail::vision_prefill_work(prompt, tower_config(), early->uses);
    require(early_work.first == 3 && early_work.second == 224,
            "the priced work before the first run carries every item");
    const auto covered_work =
        detail::vision_prefill_work(prompt, tower_config(), first_covered->uses);
    require(covered_work.first == 2 && covered_work.second == 208,
            "the covered image is not priced for the resumed request");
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
    // An image-bearing prompt is reuse-eligible only once every item carries its content digest;
    // the digest survives payload release. A text prompt keeps the identity's own answer.
    PreparedPromptData image_prompt = three_image_prompt();
    image_prompt.identity.reusable  = true;
    require(!image_prompt.reuse_eligible(),
            "an image-bearing prompt without content digests is not reuse-eligible");
    image_prompt.compute_vision_content_digests();
    require(image_prompt.reuse_eligible(),
            "an image-bearing prompt with complete content digests is reuse-eligible");
    const std::vector<VisionItem> before_release = image_prompt.vision_items;
    const auto before_chain = detail::prefix_digests(image_prompt.token_ids, before_release);
    image_prompt.release_all_media_payloads();
    require(image_prompt.reuse_eligible(),
            "releasing the payloads keeps the image-bearing prompt reuse-eligible");
    require(image_prompt.vision_items.size() == before_release.size(),
            "releasing the payloads keeps every image item");
    for (std::size_t i = 0; i < before_release.size(); ++i) {
        require(same_vision_identity(before_release[i], image_prompt.vision_items[i]),
                "releasing the payloads changes an image identity");
    }
    require(detail::prefix_digests(image_prompt.token_ids, image_prompt.vision_items) ==
                before_chain,
            "releasing the payloads changes the image-aware prefix chain");
    image_prompt.identity.reusable = false;
    require(!image_prompt.reuse_eligible(), "a token prompt without identity stays ineligible");
    PreparedPromptData text_prompt;
    text_prompt.token_ids         = {1, 2, 3};
    text_prompt.identity.reusable = true;
    require(text_prompt.reuse_eligible(), "a reusable text prompt stays reuse-eligible");
    text_prompt.identity.reusable = false;
    require(!text_prompt.reuse_eligible(), "a token prompt without identity stays ineligible");
}

void test_vision_content_digest() {
    // The hash primitive itself (FIPS 180-4 "abc").
    require(frontend::sha256_hex(frontend::sha256("abc")) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "sha256 does not reproduce the standard abc vector");
    // Incremental hashing across the padding boundaries (55/56/57 and 64/65 bytes).
    const auto reference_bytes = [](std::size_t count) {
        std::vector<std::uint8_t> bytes(count);
        for (std::size_t i = 0; i < count; ++i) {
            bytes[i] = static_cast<std::uint8_t>((i * 37U + 11U) & 0xffU);
        }
        return bytes;
    };
    const std::vector<std::pair<std::size_t, const char*>> vectors{
        {0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {55, "2900465fcb533e05a158fd2b3be0e5e3b03740d83060aa3580e0d98a96bf2384"},
        {56, "31454ff48ef36af2f08fd511bdc37d9d5855ac23e992e5ff5445cb6b7674a674"},
        {57, "bcc0a5d3791b985b7550e04ca660a6c63a589ba1edd2283c8e110e5b515df124"},
        {64, "94eb5de4943613fd048dc93393ab06877405faa39c11f53e9386083339833e7e"},
        {65, "fc518669b6eb4b4dd91827ecacef86689c725bd5bab888fd3b26dbb196eec954"},
    };
    for (const auto& [count, expected] : vectors) {
        require(frontend::sha256_hex(frontend::sha256(reference_bytes(count))) == expected,
                "sha256 diverges at a padding boundary of " + std::to_string(count) + " bytes");
    }
    const std::array<std::uint16_t, 8> bits{0x3f80, 0x0000, 0x8000, 0x7fc0,
                                            0x0001, 0xffff, 0x1234, 0xabcd};
    const VisionGrid grid{1, 2, 4};
    const auto base = frontend::vision_content_digest(bits, grid, 10, 8);
    require(base == frontend::vision_content_digest(bits, grid, 10, 8),
            "the content digest is not deterministic");
    auto changed = bits;
    changed[3] ^= 1;
    require(base != frontend::vision_content_digest(changed, grid, 10, 8),
            "a one-bit payload change does not change the content digest");
    require(base != frontend::vision_content_digest(bits, VisionGrid{1, 2, 5}, 10, 8),
            "a different grid does not change the content digest");
    require(base != frontend::vision_content_digest(bits, grid, 11, 8),
            "a different placeholder start does not change the content digest");
    require(base != frontend::vision_content_digest(bits, grid, 10, 7),
            "a different placeholder length does not change the content digest");
    // The payload's BF16 values are the input: a one-level change in one pixel-sized element
    // changes the digest, and truncating the payload changes it too.
    const std::array<std::uint16_t, 8> one_less{0x3f80, 0x0000, 0x8000, 0x7fc0,
                                                0x0001, 0xffff, 0x1234, 0xabcc};
    require(base != frontend::vision_content_digest(one_less, grid, 10, 8),
            "a one-level payload change does not change the content digest");
    require(base != frontend::vision_content_digest(std::span<const std::uint16_t>(bits).first(7),
                                                    grid, 10, 8),
            "a shorter payload does not change the content digest");
    // A one-pixel change in the decoded image reaches the BF16 payload and the digest.
    std::vector<std::uint8_t> pixels(64U * 64U * 3U, 128);
    const frontend::RgbImage image{.width = 64, .height = 64, .rgb = pixels};
    const frontend::PreparedPatches original       = frontend::prepare_image(tower_config(), image);
    const std::vector<std::uint16_t> original_bits = original.bf16_bits();
    pixels[(7U * 64U + 9U) * 3U]                   = 129;
    const frontend::RgbImage changed_pixels{.width = 64, .height = 64, .rgb = pixels};
    const frontend::PreparedPatches modified =
        frontend::prepare_image(tower_config(), changed_pixels);
    const std::vector<std::uint16_t> modified_bits = modified.bf16_bits();
    const auto merged = static_cast<std::uint32_t>(frontend::merged_token_count(original.grid));
    require(frontend::vision_content_digest(original_bits, original.grid, 0, merged) !=
                frontend::vision_content_digest(modified_bits, modified.grid, 0, merged),
            "a one-pixel image change does not change the content digest");
}

void test_prefix_digest_chain() {
    // A text-only chain is the token-only chain: the same values as before the image identity was
    // added, with no salt and no domain tag. Pinned so text reuse and checkpoints cannot move.
    const std::vector<ninfer::TokenId> text{1, 2, 3};
    const std::vector<detail::PrefixDigest> expected{
        {0x6a09e667f3bcc909ULL, 0xbb67ae8584caa73bULL},
        {0xeb9b8ba329c99a4dULL, 0x7ed057dc4cfd1f09ULL},
        {0x22e89340019130daULL, 0xa93e322b6304c706ULL},
        {0xe2630fc2a9b60272ULL, 0x32045d0ca0563f06ULL},
    };
    const auto text_digests = detail::prefix_digests(text);
    require(text_digests == expected,
            "text-only prefix digests moved from their token-only values");
    require(detail::prefix_digests(text, {}) == expected,
            "the image-aware overload changed a text-only chain");

    // One image over tokens [2, 4) of a six-token prompt: the frontier before the run is
    // unchanged, the run start and every later frontier depend on the image content.
    PreparedPromptData prompt = three_image_prompt();
    VisionItem item           = prompt.vision_items[0];
    item.grid                 = VisionGrid{1, 1, 4};
    item.token_begin          = 2;
    item.token_count          = 4;
    item.content_digest       = frontend::vision_content_digest(
        std::span<const std::uint16_t>(prompt.media_payloads[0]->span()), item.grid, 2, 4);
    const std::vector<ninfer::TokenId> tokens{5, 6, 7, 8, 9, 10};
    const std::vector<VisionItem> images{item};
    const auto with_image = detail::prefix_digests(tokens, images);
    const auto text_only  = detail::prefix_digests(tokens);
    require(with_image[0] == text_only[0] && with_image[1] == text_only[1],
            "an image changed a frontier before its run");
    for (std::size_t frontier = 2; frontier <= tokens.size(); ++frontier) {
        require(with_image[frontier] != text_only[frontier],
                "a frontier at or after the run does not depend on the image");
    }
    VisionItem different = item;
    different.content_digest->at(0) ^= 0xff;
    const std::vector<VisionItem> changed{different};
    const auto with_changed = detail::prefix_digests(tokens, changed);
    for (std::size_t frontier = 2; frontier <= tokens.size(); ++frontier) {
        require(with_changed[frontier] != with_image[frontier],
                "a different image does not change a frontier at or after the run");
    }
    // A chain rebuilt from a prefix ending exactly at the run start carries the same image at its
    // last frontier: a checkpoint's chain must match the request plan's at that frontier.
    const auto truncated =
        detail::prefix_digests(std::span<const ninfer::TokenId>(tokens).first(2), images);
    require(truncated.back() == with_image[2],
            "a prefix ending at the run start rebuilt a different image frontier");
    // A missing digest and a malformed run are refused by name, never silently ignored.
    const auto refuses = [&](std::vector<VisionItem> records, const char* what) {
        try {
            (void)detail::prefix_digests(tokens, records);
        } catch (const std::invalid_argument&) { return; }
        require(false, what);
    };
    std::vector<VisionItem> absent{item};
    absent[0].content_digest.reset();
    refuses(absent, "an image without a content digest is not refused");
    std::vector<VisionItem> empty{item};
    empty[0].token_count = 0;
    refuses(empty, "an empty image run is not refused");
    std::vector<VisionItem> overlapping{item, item};
    overlapping[1].token_begin = 3;
    refuses(overlapping, "overlapping image runs are not refused");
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
    test_vision_content_digest();
    test_prefix_digest_chain();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
