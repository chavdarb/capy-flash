#pragma once

#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/frontend/tokenizer.h"

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// Token frontiers of a rendered chat prompt where a shorter conversation's prompt ends, i.e. the
// prefixes reusable across turns. The template renders, in order: the tool declaration block
// (when tools are declared), the messages, and the thinking-effort block right before the first
// non-system message (after all messages when there is none). Every block ends with
// <|end_message|>; an assistant message ends with <|content_model_end_sampling|>. Client text is
// encoded literally, so these control tokens appear only as block delimiters.
struct PromptLayout {
    // End of the tool declaration block.
    std::optional<std::uint32_t> tool_frontier;
    // End of the effort block: the shared preamble of tools, leading system messages and effort.
    std::uint32_t leading_frontier = 0;
    // Index n: the prompt of the first n messages (rendered alone) is exactly this token prefix;
    // absent when it is not a prefix (between leading system messages, whose shorter rendering
    // places the effort block earlier).
    std::vector<std::optional<std::uint32_t>> message_frontiers;
};

struct LayoutTokens {
    int message_system = -1;
    int end_message    = -1;
    int end_sampling   = -1;
    // The image placeholder every rendered image part holds once (kImagePlaceholder).
    int image_placeholder = -1;
};

[[nodiscard]] LayoutTokens layout_tokens(const Tokenizer& tokenizer);

// Throws std::logic_error when the ids do not have the block structure of `messages`.
[[nodiscard]] PromptLayout inspect_prompt_layout(std::span<const int> ids,
                                                 std::span<const ChatMessage> messages,
                                                 bool has_tools, const LayoutTokens& tokens);

// The image placeholder of the Inkling 2 chat: the processor's own `image_token`, kept as a word of
// the vocabulary because the visual vectors overwrite its embeddings (the vision component's
// processor_config.json, and `Inkling2Processor.__init__`'s default in processing_inkling2.py).
inline constexpr std::string_view kImagePlaceholder = "<|unused_200054|>";

// The length every image's placeholder expands to, in prompt order: the processor replaces the one
// placeholder of an image by `image_token * int(image_grid_thw[image_idx].prod())`
// (`Inkling2Processor.replace_image_token`), i.e. by its merged token count, the tile grid of the
// image in raster order. Nothing reorders them: the merged vectors of an image come out of the
// tower in that same order, four sub-patch rows per merged token (M0 README answer (e)), so the
// k-th copy of the run takes the k-th merged vector.
[[nodiscard]] std::vector<std::size_t> image_expansion_lengths(std::span<const VisionGrid> images);

// One image's expanded placeholder run in an encoded prompt.
struct ImageTokenRun {
    std::size_t token_begin = 0;
    std::size_t token_count = 0; // the image's merged token count
    std::size_t item_index  = 0; // which image of `images` it belongs to
};

// Expands every image's single placeholder into its grid's merged-token run, in prompt order: the
// rendered chat holds one placeholder per image part (the checkpoint template emits exactly that),
// and the reference processor replaces each one by `merged_token_count(grid)` copies
// (`Inkling2Processor.replace_image_token`). The ids are the tokenizer's output, so a placeholder
// inside client text is ordinary text and never reaches this function. Throws
// std::invalid_argument when the placeholder count differs from `images.size()`, when a grid is
// not single-frame, or when the result would overflow the token-count domain.
[[nodiscard]] std::vector<TokenId> expand_image_placeholders(std::span<const TokenId> ids,
                                                             std::int32_t placeholder,
                                                             std::span<const VisionGrid> images);

// The runs of the `placeholder` token of `ids`, paired with `images` in prompt order: every image
// has exactly one nonempty run, the runs are ordered and disjoint, and every run holds exactly its
// image's expansion length. The token spans are where the tower's merged vectors are spliced into
// the prompt embeddings. Throws std::invalid_argument when the runs and the images do not agree; a
// placeholder id that no image uses is one of those.
[[nodiscard]] std::vector<ImageTokenRun> image_token_runs(std::span<const TokenId> ids,
                                                          std::int32_t placeholder,
                                                          std::span<const VisionGrid> images);

} // namespace ninfer::models::inkling2::frontend
