#pragma once

#include "models/inkling2/frontend/digest.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/prompt_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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

// The content identity of one image, retained by VisionItem after its host payload is released.
using VisionContentDigest = frontend::Sha256Digest;

// One image of a prepared prompt: the processor's grid and the placeholder run its merged vectors
// replace, in prompt order (frontend::image_token_runs over the encoded prompt). The packed payload
// row ranges follow from the grids (program/vision_control.cpp checks them).
struct VisionItem {
    frontend::VisionGrid grid;
    std::uint32_t token_begin = 0; // the run's first prompt token
    std::uint32_t token_count = 0; // the run's length: the grid's merged token count
    // SHA-256 of the canonical BF16 patch bytes plus the grid and span
    // (frontend::vision_content_digest). Absent until the request front end seals it from the
    // payload; it stays valid after release_all_media_payloads() because it is part of the item,
    // not of the payload.
    std::optional<VisionContentDigest> content_digest;
};

// Whether two items describe the same image output: digest, grid and placeholder span all agree.
// A missing digest never matches.
[[nodiscard]] inline bool same_vision_identity(const VisionItem& left,
                                               const VisionItem& right) noexcept {
    return left.content_digest && right.content_digest &&
           *left.content_digest == *right.content_digest &&
           left.grid.temporal == right.grid.temporal && left.grid.height == right.grid.height &&
           left.grid.width == right.grid.width && left.token_begin == right.token_begin &&
           left.token_count == right.token_count;
}

struct PrepareStats {
    double seconds          = 0.0;
    double tokenize_seconds = 0.0;
    // Image preparation: the wall clock spent decoding, tiling and packing the prompt's images.
    double media_seconds        = 0.0;
    std::size_t media_items     = 0;
    std::size_t media_bytes     = 0; // encoded input bytes of every image
    std::uint64_t raw_patches   = 0; // sub-patch rows handed to the tower
    std::uint64_t vision_tokens = 0; // merged prompt tokens the runs expand to
    std::size_t patch_bytes     = 0; // BF16 payload bytes retained by the prompt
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

    // Whether this prompt may seed or match a reusable prefix. Text prompts keep the identity's own
    // answer. An image-bearing prompt is eligible only when every image carries its content
    // digest: the prefix identity then compares token ids and image content (the frontier digests
    // mix each digest at its run start, resident identity keeps the same records, and admission
    // requires digest, grid and placeholder span to match before a covered run may be reused).
    [[nodiscard]] bool reuse_eligible() const noexcept {
        return identity.reusable &&
               std::all_of(vision_items.begin(), vision_items.end(),
                           [](const VisionItem& item) { return item.content_digest.has_value(); });
    }

    // Fills every item's content digest from its payload's BF16 bytes and the item's grid and span.
    // The request front end calls this once the payloads exist and before any of them is released;
    // it is idempotent. Refuses a prompt whose item and payload slots are not one-to-one or whose
    // payload is already gone, both of which would make the sealed identity incomplete.
    void compute_vision_content_digests();

    // Drops every host patch payload while keeping the items' structural identity (including the
    // content digest), as VisionPrefillSession's releases do (PreparedMediaPayload above).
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
