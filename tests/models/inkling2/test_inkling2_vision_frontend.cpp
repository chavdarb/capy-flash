// Inkling 2 Vision frontend (the request path M8 adds): the checkpoint's own template render, the
// image parts, and the expanded prompt against the pinned Transformers reference.
//
// The golden (tests/fixtures/inkling2_vision/prompt_golden.json, written by
// tools/inkling2_vision/prompt_golden.py and re-verified by it) pins what the reference does with
// one conversation that carries two images, a tool declaration and text before and around an
// image: the rendered text, the token ids after `Inkling2Processor.replace_image_token` expanded
// each image's single marker, the per-image `image_grid_thw`, and the token span of every run.
// This test rebuilds the same conversation from the fixture's messages and image files, renders it
// with the artifact's template, and requires:
//
//   * the rendered text and the expanded token ids to be exactly the reference's;
//   * `image_placeholder_token` to be the processor's marker id, and each item's grid and span to
//     be the reference's;
//   * content digests to be sealed, the prompt to be reuse-eligible, and the summary/stats to carry
//     the media;
//   * count_tokens to return the same expanded length as preparation (the Messages usage parity);
//   * a text-only prompt under the same frontend to be unchanged;
//   * refusals: media with vision disabled, video, image content on an assistant message, empty
//     bytes, and an image past the configured per-item ceiling (BudgetExceeded in preparation and
//     in count_tokens alike).
//
// Needs the checkpoint's tokenizer files in NINFER_TEST_INKLING2_TOKENIZER_DIR; skips (77) without
// them. CPU only.

#include "models/inkling2/config.h"
#include "models/inkling2/frontend/chat_template.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/prepared_prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ink = ninfer::models::inkling2;
using Json    = nlohmann::json;
using ninfer::ChatMessage;
using ninfer::ChatRole;
using ninfer::MediaKind;
using ninfer::MessagePart;
using ninfer::MessagePartKind;
using ninfer::PromptInput;
using ninfer::RequestError;
using ninfer::RequestErrorKind;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// The released tower's geometry (the 13 members of the checkpoint's vision_config).
ink::VisionConfig tower_config() {
    return ink::VisionConfig{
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

struct FrontendFiles {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string generation_config_json;
    std::string chat_template;
};

ink::Frontend make(const FrontendFiles& files, const ink::VisionConfig* vision,
                   std::uint32_t max_item_vision_tokens = 4096) {
    return ink::make_frontend({.tokenizer_json         = files.tokenizer_json,
                               .tokenizer_config_json  = files.tokenizer_config_json,
                               .chat_template_jinja    = files.chat_template,
                               .generation_config_json = files.generation_config_json,
                               .vision                 = vision},
                              {.max_context            = 4096,
                               .vision_enabled         = vision != nullptr,
                               .max_item_vision_tokens = max_item_vision_tokens});
}

ChatRole role_of(const std::string& name) {
    if (name == "system") { return ChatRole::System; }
    if (name == "developer") { return ChatRole::Developer; }
    if (name == "user") { return ChatRole::User; }
    if (name == "assistant") { return ChatRole::Assistant; }
    if (name == "tool") { return ChatRole::Tool; }
    throw std::runtime_error("unknown role " + name);
}

// Rebuilds the golden's conversation: string content is one text part, list content keeps its part
// order, and each image part takes the next image file's bytes in prompt order.
PromptInput build_input(const Json& golden, const std::vector<std::string>& images) {
    PromptInput input;
    std::size_t next_image = 0;
    for (const Json& item : golden.at("messages")) {
        ChatMessage message;
        message.role        = role_of(item.at("role").get<std::string>());
        const Json& content = item.at("content");
        const auto add_text = [&message](const std::string& text) {
            message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = text});
        };
        const auto add_image = [&] {
            if (next_image >= images.size()) { throw std::runtime_error("too many images"); }
            MessagePart part{.kind = MessagePartKind::Media};
            part.media.kind       = MediaKind::Image;
            part.media.media_type = "image/png";
            part.media.bytes.assign(images[next_image].begin(), images[next_image].end());
            ++next_image;
            message.parts.push_back(std::move(part));
        };
        if (content.is_string()) {
            add_text(content.get<std::string>());
        } else {
            for (const Json& part : content) {
                if (part.value("type", "") == "image") {
                    add_image();
                } else {
                    add_text(part.value("text", ""));
                }
            }
        }
        input.messages.push_back(std::move(message));
    }
    for (const Json& tool : golden.at("tools")) { input.options.tool_jsons.push_back(tool.dump()); }
    return input;
}

template <class Fn>
void refuses(Fn&& fn, RequestErrorKind kind, const char* named, const char* what) {
    try {
        fn();
    } catch (const RequestError& error) {
        if (error.kind() != kind) {
            check(false, std::string(what) + ": wrong RequestError kind");
            return;
        }
        if (std::string(error.what()).find(named) == std::string::npos) {
            check(false,
                  std::string(what) + ": message does not name \"" + named + "\": " + error.what());
            return;
        }
        return;
    }
    check(false, std::string(what) + ": nothing was refused");
}

void golden_prompt(const FrontendFiles& files, const Json& golden,
                   const std::vector<std::string>& images) {
    const ink::VisionConfig vision = tower_config();
    const ink::Frontend frontend   = make(files, &vision);
    const PromptInput input        = build_input(golden, images);

    // The template maps the image parts to its image blocks; the rendered text is the reference's.
    const ink::frontend::CompiledChatTemplate chat =
        ink::frontend::CompiledChatTemplate::resolve(files.chat_template);
    const ink::frontend::RenderedChat rendered = chat.render(input.messages, input.options);
    check(rendered.text == golden.at("rendered_text").get<std::string>(),
          "the rendered chat with image parts differs from the reference's");

    const ink::PreparedPrompt prepared = frontend.prepare(input);
    const std::vector<ninfer::TokenId> want =
        golden.at("input_ids").get<std::vector<ninfer::TokenId>>();
    const std::span<const ninfer::TokenId> got = prepared.token_ids();
    std::size_t first                          = 0;
    while (first < got.size() && first < want.size() && got[first] == want[first]) { ++first; }
    check(got.size() == want.size() && first == want.size(),
          "expanded token ids differ from the reference at " + std::to_string(first) + " (sizes " +
              std::to_string(got.size()) + "/" + std::to_string(want.size()) + ")");

    const ink::PreparedPromptData& data = ink::PreparedPromptAccess::view(prepared);
    check(data.image_placeholder_token == golden.at("placeholder_id").get<std::int32_t>(),
          "the prompt's placeholder token is not the processor's image token");
    const Json& meta = golden.at("images_meta");
    check(data.vision_items.size() == meta.size(), "the prompt does not carry every image");
    check(data.media_payloads.size() == data.vision_items.size(),
          "the prompt's payload slots are not one-to-one with its images");
    std::uint64_t vision_tokens = 0;
    std::size_t patch_bytes     = 0;
    for (std::size_t index = 0; index < data.vision_items.size() && index < meta.size(); ++index) {
        const ink::VisionItem& item          = data.vision_items[index];
        const Json& expected                 = meta[index];
        const std::vector<std::int32_t> grid = expected.at("grid").get<std::vector<std::int32_t>>();
        check(item.grid.temporal == grid[0] && item.grid.height == grid[1] &&
                  item.grid.width == grid[2],
              "image " + std::to_string(index) + ": grid differs from the reference");
        const std::vector<std::size_t> span = expected.at("span").get<std::vector<std::size_t>>();
        check(item.token_begin == span[0] && item.token_count == span[1] - span[0],
              "image " + std::to_string(index) + ": placeholder span differs from the reference");
        check(item.token_count == expected.at("merged").get<std::size_t>(),
              "image " + std::to_string(index) + ": run length is not the merged count");
        check(item.content_digest.has_value(), "image was not sealed with its content digest");
        const auto& payload = data.media_payloads[index];
        check(payload != nullptr && payload->patches != nullptr,
              "image payload was released before preparation finished");
        if (payload) {
            vision_tokens += item.token_count;
            patch_bytes += payload->patch_elements * sizeof(std::uint16_t);
        }
    }
    check(data.reuse_eligible(), "an image prompt with sealed items is not reuse-eligible");
    const ninfer::PromptSummary summary = prepared.summary();
    check(summary.has_media, "the prompt summary does not report its media");
    check(summary.prompt_tokens == got.size(), "summary token count is not the expanded length");
    const ninfer::PromptPreparationStats stats = prepared.preparation_stats();
    check(stats.media_items == data.vision_items.size(), "stats do not count the images");
    check(stats.vision_tokens == vision_tokens, "stats do not carry the merged token count");
    check(stats.patch_bytes == patch_bytes, "stats do not carry the retained payload bytes");
    check(stats.raw_patches == patch_bytes / (2U * 1200U),
          "stats do not carry the sub-patch row count");
    check(stats.media_preprocess_seconds <= stats.seconds,
          "media preparation time is not inside the preparation time");

    // The Messages usage parity (R4): counting the same input expands the same characters.
    const ink::Frontend counting = make(files, &vision);
    check(counting.count_tokens(build_input(golden, images)) == got.size(),
          "count_tokens does not expand the images the prompt carries");
}

void text_only(const FrontendFiles& files) {
    const ink::VisionConfig vision = tower_config();
    PromptInput input;
    input.messages.push_back(
        {.role = ChatRole::User, .parts = {{.kind = MessagePartKind::Text, .text = "hello"}}});
    input.messages.push_back(
        {.role = ChatRole::Assistant, .parts = {{.kind = MessagePartKind::Text, .text = "hi"}}});
    input.messages.push_back(
        {.role = ChatRole::User, .parts = {{.kind = MessagePartKind::Text, .text = "again"}}});
    const ink::Frontend with_vision    = make(files, &vision);
    const ink::Frontend without_vision = make(files, nullptr);
    const auto with                    = with_vision.prepare(input);
    const auto without                 = without_vision.prepare(input);
    check(std::equal(with.token_ids().begin(), with.token_ids().end(), without.token_ids().begin(),
                     without.token_ids().end()),
          "enabling vision changed a text-only prompt's token ids");
    check(!with.summary().has_media && !without.summary().has_media,
          "a text-only prompt reports media");
    const ink::PreparedPromptData& data = ink::PreparedPromptAccess::view(with);
    check(data.image_placeholder_token < 0 && data.media_payloads.empty(),
          "a text-only prompt carries image state");
    check(with_vision.count_tokens(input) == with.token_ids().size(),
          "count_tokens changed for a text-only prompt");
}

void refusals(const FrontendFiles& files, const Json& golden,
              const std::vector<std::string>& images) {
    const ink::VisionConfig vision = tower_config();
    const ink::Frontend enabled    = make(files, &vision);
    const ink::Frontend disabled   = make(files, nullptr);

    PromptInput text_with_image;
    {
        MessagePart part{.kind = MessagePartKind::Media};
        part.media.bytes.assign(images.front().begin(), images.front().end());
        text_with_image.messages.push_back(
            {.role  = ChatRole::User,
             .parts = {{.kind = MessagePartKind::Text, .text = "look"}, std::move(part)}});
    }
    bool disabled_refused = false;
    try {
        (void)disabled.prepare(text_with_image);
    } catch (const std::invalid_argument& error) {
        disabled_refused =
            std::string(error.what()).find("Vision is disabled") != std::string::npos;
    }
    check(disabled_refused, "media with vision disabled was accepted");

    const auto with_kind = [&](MediaKind kind, ChatRole role) {
        PromptInput input;
        MessagePart part{.kind = MessagePartKind::Media};
        part.media.kind = kind;
        part.media.bytes.assign(images.front().begin(), images.front().end());
        input.messages.push_back({.role = role, .parts = {std::move(part)}});
        return input;
    };
    refuses([&] { (void)enabled.prepare(with_kind(MediaKind::Video, ChatRole::User)); },
            RequestErrorKind::InvalidMedia, "video", "video input");
    refuses([&] { (void)enabled.prepare(with_kind(MediaKind::Image, ChatRole::Assistant)); },
            RequestErrorKind::InvalidMedia, "user and tool", "an image on an assistant message");
    {
        PromptInput empty;
        MessagePart part{.kind = MessagePartKind::Media};
        empty.messages.push_back({.role = ChatRole::User, .parts = {std::move(part)}});
        refuses([&] { (void)enabled.prepare(empty); }, RequestErrorKind::InvalidMedia, "no bytes",
                "an image part with no bytes");
    }
    // The per-item ceiling is the configured one, not the registered maximum: a 2x4-tile image
    // needs 8 merged tokens and is refused under a ceiling of 4, in preparation and in counting.
    const ink::Frontend capped = make(files, &vision, 4);
    refuses([&] { (void)capped.prepare(build_input(golden, images)); },
            RequestErrorKind::MediaBudgetExceeded, "ceiling", "an image past the ceiling");
    refuses([&] { (void)capped.count_tokens(build_input(golden, images)); },
            RequestErrorKind::MediaBudgetExceeded, "ceiling", "counting an image past the ceiling");
}

} // namespace

int main() {
    const char* directory = std::getenv("NINFER_TEST_INKLING2_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: NINFER_TEST_INKLING2_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::string dir = directory;
        const FrontendFiles files{
            .tokenizer_json         = read_file(dir + "/tokenizer.json"),
            .tokenizer_config_json  = read_file(dir + "/tokenizer_config.json"),
            .generation_config_json = read_file(dir + "/generation_config.json"),
            .chat_template          = read_file(dir + "/chat_template.jinja")};
        const std::string root = std::string(NINFER_SOURCE_DIR);
        const Json golden =
            Json::parse(read_file(root + "/tests/fixtures/inkling2_vision/prompt_golden.json"));
        std::vector<std::string> images;
        for (const Json& image : golden.at("images")) {
            images.push_back(read_file(root + "/" + image.at("path").get<std::string>()));
        }
        golden_prompt(files, golden, images);
        text_only(files);
        refusals(files, golden, images);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "inkling2 vision frontend: reference-expanded ids and spans, count_tokens "
                 "parity, text path unchanged, refusals passed\n";
    return 0;
}
