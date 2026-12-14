#include "models/inkling2/frontend/prompt_layout.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2::frontend {
namespace {

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

int require(const Tokenizer& tokenizer, std::string_view content) {
    const auto id = tokenizer.added_token_id(content);
    if (!id) { throw std::invalid_argument("tokenizer lacks " + std::string(content)); }
    return *id;
}

} // namespace

LayoutTokens layout_tokens(const Tokenizer& tokenizer) {
    return LayoutTokens{.message_system    = require(tokenizer, "<|message_system|>"),
                        .end_message       = require(tokenizer, "<|end_message|>"),
                        .end_sampling      = require(tokenizer, "<|content_model_end_sampling|>"),
                        .image_placeholder = require(tokenizer, kImagePlaceholder)};
}

PromptLayout inspect_prompt_layout(std::span<const int> ids, std::span<const ChatMessage> messages,
                                   bool has_tools, const LayoutTokens& tokens) {
    std::size_t pos = 0;
    // Index after the next occurrence of `token` at or after pos.
    const auto after_next = [&](int token) {
        for (std::size_t i = pos; i < ids.size(); ++i) {
            if (ids[i] == token) { return i + 1; }
        }
        throw std::logic_error("prompt tokens lack the block structure of the chat template");
    };
    const auto frontier = [](std::size_t value) { return static_cast<std::uint32_t>(value); };

    PromptLayout layout;
    layout.message_frontiers.assign(messages.size() + 1, std::nullopt);
    if (has_tools) {
        if (ids.empty() || ids[0] != tokens.message_system) {
            throw std::logic_error("prompt does not open with the tool declaration block");
        }
        pos                  = after_next(tokens.end_message);
        layout.tool_frontier = frontier(pos);
    }
    std::size_t first = 0;
    while (first < messages.size() && instruction(messages[first].role)) { ++first; }

    const auto take_effort = [&] {
        if (pos >= ids.size() || ids[pos] != tokens.message_system) {
            throw std::logic_error("prompt lacks the thinking-effort block");
        }
        pos                     = after_next(tokens.end_message);
        layout.leading_frontier = frontier(pos);
    };
    for (std::size_t index = 0; index <= messages.size(); ++index) {
        if (index == first) {
            take_effort();
            layout.message_frontiers[index] = frontier(pos);
        } else if (index > first) {
            layout.message_frontiers[index] = frontier(pos);
        }
        if (index == messages.size()) { break; }
        const ChatMessage& message = messages[index];
        if (message.role == ChatRole::Assistant) {
            pos = after_next(tokens.end_sampling);
        } else {
            const std::size_t blocks = message.parts.size() <= 1 ? 1 : message.parts.size();
            for (std::size_t block = 0; block < blocks; ++block) {
                pos = after_next(tokens.end_message);
            }
        }
    }
    if (pos != ids.size()) {
        throw std::logic_error("prompt tokens continue past the last chat template block");
    }
    return layout;
}

std::vector<std::size_t> image_expansion_lengths(std::span<const VisionGrid> images) {
    std::vector<std::size_t> lengths;
    lengths.reserve(images.size());
    for (const VisionGrid& image : images) {
        if (image.temporal != 1) {
            throw std::invalid_argument(
                "image placeholder runs cover one frame: a multi-frame grid is video");
        }
        lengths.push_back(static_cast<std::size_t>(merged_token_count(image)));
    }
    return lengths;
}

std::vector<TokenId> expand_image_placeholders(std::span<const TokenId> ids,
                                               std::int32_t placeholder,
                                               std::span<const VisionGrid> images) {
    const std::vector<std::size_t> lengths = image_expansion_lengths(images);
    std::size_t placeholders               = 0;
    for (const TokenId id : ids) {
        if (id == placeholder) { ++placeholders; }
    }
    if (placeholders != images.size()) {
        throw std::invalid_argument(
            "image placeholder count does not match the prompt: " + std::to_string(placeholders) +
            " placeholders for " + std::to_string(images.size()) + " images");
    }
    std::size_t total = ids.size() - placeholders;
    for (const std::size_t length : lengths) {
        if (length > std::numeric_limits<std::size_t>::max() - total) {
            throw std::overflow_error("expanded image placeholders exceed the token-count domain");
        }
        total += length;
    }
    std::vector<TokenId> expanded;
    expanded.reserve(total);
    std::size_t image = 0;
    for (const TokenId id : ids) {
        if (id != placeholder) {
            expanded.push_back(id);
            continue;
        }
        expanded.insert(expanded.end(), lengths[image], placeholder);
        ++image;
    }
    return expanded;
}

std::vector<ImageTokenRun> image_token_runs(std::span<const TokenId> ids, std::int32_t placeholder,
                                            std::span<const VisionGrid> images) {
    const std::vector<std::size_t> lengths = image_expansion_lengths(images);
    // The images consume the placeholder tokens in prompt order, each taking its expansion length
    // from where the previous image stopped: the reference processor concatenates the expanded runs
    // (`processing_inkling2.py`, `replace_image_token`) and scatters the tower's merged vectors
    // into them sequentially, so two adjacent images form one run the two images split between
    // them.
    std::vector<ImageTokenRun> runs;
    runs.reserve(images.size());
    std::size_t cursor = 0;
    for (std::size_t image = 0; image < images.size(); ++image) {
        while (cursor < ids.size() && ids[cursor] != placeholder) {
            ++cursor; // text between this image's run and the previous one
        }
        std::size_t end = cursor;
        while (end < ids.size() && ids[end] == placeholder) { ++end; }
        if (end - cursor < lengths[image]) {
            throw std::invalid_argument(
                "image placeholder run does not match its grid: " + std::to_string(end - cursor) +
                " tokens at " + std::to_string(cursor) + ", image " + std::to_string(image) +
                " needs " + std::to_string(lengths[image]));
        }
        // A run longer than this image needs is shared with the next image (adjacent images),
        // which the next round consumes; a surplus no image consumes fails the scan below.
        runs.push_back(ImageTokenRun{
            .token_begin = cursor, .token_count = lengths[image], .item_index = image});
        cursor += lengths[image];
    }
    // A placeholder the prompt holds after the last image is a run with no image behind it.
    for (std::size_t index = cursor; index < ids.size(); ++index) {
        if (ids[index] == placeholder) {
            throw std::invalid_argument("prompt holds more image placeholder runs than images");
        }
    }
    return runs;
}

} // namespace ninfer::models::inkling2::frontend
