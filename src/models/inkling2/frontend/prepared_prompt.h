#pragma once

#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/prompt_layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::inkling2 {

struct PromptIdentity {
    // False for raw token prompts that must not seed or match reusable prefixes.
    bool reusable = true;
};

// The BF16 patch payload of one image, owned by the prompt and released once its item has been
// encoded (the Vision prefill session frees it after the tower consumed the rows). The slots stay
// indexed one-to-one with vision_items for the prompt's lifetime, so a released payload keeps the
// item's structural identity (the qwen PreparedMediaPayload mechanism, inkling2-vision-plan.md
// D3/D1).
struct PreparedMediaPayload {
    // Row-major BF16 bits: patch_row_count(grid) rows of 3 * patch_size^2 values in the merge-block
    // order the tower reads them (frontend/processor.h).
    std::unique_ptr<std::uint16_t[]> patches;
    std::size_t patch_elements = 0;

    [[nodiscard]] std::span<const std::uint16_t> span() const noexcept {
        return {patches.get(), patch_elements};
    }
};

// One image of a prepared prompt: the processor's grid and the placeholder run its merged vectors
// replace, in prompt order (frontend::image_token_runs over the encoded prompt). The packed payload
// row ranges follow from the grids (program/vision_control.cpp checks them).
struct VisionItem {
    frontend::VisionGrid grid;
    std::uint32_t token_begin = 0; // the run's first prompt token
    std::uint32_t token_count = 0; // the run's length: the grid's merged token count
};

struct PrepareStats {
    double seconds          = 0.0;
    double tokenize_seconds = 0.0;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    PromptIdentity identity;
    // Reusable-prefix frontiers of a chat prompt (empty layout for token prompts).
    frontend::PromptLayout layout;
    ContextCacheHints context_cache;
    // Tool names declared but removed for this turn: calls naming them stay text.
    std::vector<std::string> filtered_out_tool_names;
    // Continuation: the tokens appended after the chat prompt, replayed into the output session
    // so decoding resumes in the message they leave open.
    std::vector<TokenId> resume_tokens;
    // The prompt's images, in prompt order, and their one-to-one patch payloads (empty for a text
    // prompt). The placeholder token every run is made of: kImagePlaceholder's id in this
    // tokenizer, kept so admission can re-check the runs against the token ids
    // (frontend::image_token_runs).
    std::vector<VisionItem> vision_items;
    std::vector<std::shared_ptr<const PreparedMediaPayload>> media_payloads;
    std::int32_t image_placeholder_token = -1;
    // A chat prompt: the model's turn starts with its thinking message (always, at any effort).
    bool starts_in_reasoning = false;
    bool has_active_tools    = false;
    bool continuation        = false;
    PrepareStats prepare;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    // Whether this prompt may seed or match a reusable prefix. An image-bearing prompt is not
    // reuse-eligible until M7b widens the identity: the frontier digests compare token ids only,
    // and two different images on the same tile grid share exactly the same placeholder run, so a
    // resident state computed from another image would be substituted for this one. The prefix
    // and its checkpoints stay sound for text prompts (this predicate is the `identity.reusable`
    // contract of program/planning); the M7b identity carries the image content digest, grid and
    // placeholder span, retained after payload release, in PromptIdentity, the digests
    // plan_request stores, resident_matches/checkpoint, and the skip in vision_uses.
    [[nodiscard]] bool reuse_eligible() const noexcept { return identity.reusable && !has_media(); }

    // Drops every host patch payload while keeping the items' structural identity, as
    // VisionPrefillSession's releases do (PreparedMediaPayload above).
    void release_all_media_payloads() noexcept {
        for (auto& payload : media_payloads) { payload.reset(); }
    }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::models::inkling2
