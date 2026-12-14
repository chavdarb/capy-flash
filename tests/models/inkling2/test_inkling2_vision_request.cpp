// End-to-end image requests through the public Engine on an artifact with the vision component
// (the synthetic one: tools/capy_flash/make_test_inkling2_artifact.sh). This is the M8 route the
// serving layer uses: a PromptInput with a decoded image part reaches the frontend, the tower
// encodes it, and the merged rows land in the prompt's placeholder run.
//
// What the test requires:
//
//   (i)  startup: --max-vision-tokens above the model's registered 4096 is refused by name (D7),
//        before any model is loaded; the same options without the flag start.
//   (ii) count_tokens of an image prompt equals the prepared prompt's expanded token count (the
//        Messages usage parity).
//   (iii) an image request generates, and the same image on the next turn resumes at the resident
//        prompt anchor and reuses the image's prefix: the image run is covered by the resident
//        state, so the tower does not encode it again, and the resumed run generates exactly the
//        cold run's tokens (allow_prefix_reuse=false) with every prompt token in its own block
//        (--prefill-chunk 1), so the block boundaries agree.
//   (iv) the same-grid replacement (img_small.png and its grayscale img_small_gray.png: identical
//        token ids, different pixels) does not reuse the resident state: the content digest differs
//        and the request starts from the root, never splicing the other image's columns.
//
// Usage: ninfer_inkling2_vision_request_test --artifact X.ninfer [--tp 1|2] [--vision-device N].
// Without --artifact it skips (77). CUDA device; one artifact at a time.

#include "ninfer/engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;

int failures = 0;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

PromptInput image_prompt(std::vector<std::uint8_t> bytes, std::string text) {
    MessagePart image;
    image.kind              = MessagePartKind::Media;
    image.media.kind        = MediaKind::Image;
    image.media.media_type  = "image/png";
    image.media.source_name = "fixture.png";
    image.media.bytes       = std::move(bytes);
    PromptInput input;
    input.messages.push_back(ChatMessage{
        .role  = ChatRole::User,
        .parts = {std::move(image), MessagePart{.kind = MessagePartKind::Text, .text = text}}});
    return input;
}

struct Turn {
    std::vector<TokenId> generated;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t reused        = 0;
    PrefixReusePath path        = PrefixReusePath::Root;
    double prefill_seconds      = 0.0;
    double vision_seconds       = 0.0;
};

Turn run(Engine& engine, PreparedPrompt prompt, bool allow_reuse, const char* label,
         std::uint32_t output_tokens = 24) {
    RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = output_tokens;
    options.execution.allow_prefix_reuse      = allow_reuse;
    GenerationResult result = engine.generate(std::move(prompt), std::move(options), nullptr);
    Turn out{.generated       = std::move(result.generated_token_ids),
             .prompt_tokens   = result.prompt.prompt_tokens,
             .reused          = result.reused_prompt_tokens,
             .path            = result.prefix_reuse_path,
             .prefill_seconds = result.timings.prefill_seconds,
             .vision_seconds  = result.timings.vision_seconds};
    std::printf("%-12s prompt %5zu | reused %5u | prefilled %5zu | path %d | generated %zu | "
                "prefill %.3f s | vision %.3f s\n",
                label, result.prompt.prompt_tokens, out.reused,
                result.prompt.prompt_tokens - out.reused, static_cast<int>(out.path),
                out.generated.size(), out.prefill_seconds, out.vision_seconds);
    return out;
}

std::vector<TokenId> joined(std::vector<TokenId> tokens, const std::vector<TokenId>& extra) {
    tokens.insert(tokens.end(), extra.begin(), extra.end());
    return tokens;
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact;
    int tp = 1;
    std::optional<int> vision_device;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            artifact = argv[i + 1];
        } else if (option == "--tp") {
            tp = std::atoi(argv[i + 1]);
        } else if (option == "--vision-device") {
            vision_device = std::atoi(argv[i + 1]);
        }
    }
    if (artifact.empty()) {
        std::printf("skip: no --artifact\n");
        return 77;
    }
    try {
        EngineOptions options;
        options.artifact_path   = artifact;
        options.tp              = tp;
        options.devices         = tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
        options.max_context     = 4096;
        options.kv_capacity     = KvCapacityPolicy::explicit_capacity(4096);
        options.max_concurrency = 1;
        options.prefill_chunk   = 1;
        options.enable_vision   = true;
        options.vision_device   = vision_device;

        // (i) D7: a ceiling above the registered per-item bound has no execution behind it.
        {
            EngineOptions too_large     = options;
            too_large.max_vision_tokens = 8192;
            bool named                  = false;
            try {
                Engine rejected(too_large);
            } catch (const std::invalid_argument& error) {
                named = std::string(error.what()).find("--max-vision-tokens") != std::string::npos;
            }
            check(named, "--max-vision-tokens above 4096 is refused by name");
        }

        Engine engine(options);
        const std::string root = std::string(NINFER_SOURCE_DIR);
        const auto image_a     = read_file(root + "/tests/fixtures/inkling2/images/img_small.png");
        const auto image_b = read_file(root + "/tests/fixtures/inkling2/images/img_small_gray.png");
        const std::string question = "Describe the picture.";

        // (ii) the counted prompt is the prepared prompt the generation carries.
        PromptInput text_only;
        text_only.messages.push_back(
            {.role = ChatRole::User, .parts = {{.kind = MessagePartKind::Text, .text = question}}});
        const std::uint32_t text_tokens = engine.count_tokens(text_only);
        const std::uint32_t counted     = engine.count_tokens(image_prompt(image_a, question));
        PreparedPrompt first            = engine.prepare(image_prompt(image_a, question));
        check(counted == first.token_ids().size(),
              "count_tokens equals the expanded prompt (" + std::to_string(counted) + " tokens)");
        check(counted > text_tokens, "the image's placeholder run expanded the prompt");

        // (iii) turn 1 from the root, then the same image continued: the resident anchor covers the
        // image run, so the turn resumes without encoding it again.
        const Turn r1 = run(engine, std::move(first), true, "r1 root");
        check(!r1.generated.empty() && r1.path == PrefixReusePath::Root && r1.reused == 0,
              "r1 starts from the root");
        check(r1.vision_seconds > 0.0, "r1 encoded the image and reports it as Vision time");
        const std::uint32_t image_prompt_tokens = counted;

        std::vector<TokenId> appended   = r1.generated;
        const std::vector<TokenId> tail = engine.tokenize_text(" Keep it short.");
        appended                        = joined(std::move(appended), tail);
        const Turn r2 =
            run(engine, engine.prepare_continuation(image_prompt(image_a, question), appended),
                true, "r2 resumed");
        // The resident endpoint is r1's executed tokens (its prompt plus the generated tokens the
        // decoder has consumed); the image run lies inside it.
        check(r2.path == PrefixReusePath::PrivateEndpoint && r2.reused > image_prompt_tokens &&
                  r2.reused < r2.prompt_tokens,
              "r2 resumes past the image run (reused " + std::to_string(r2.reused) + " of " +
                  std::to_string(r2.prompt_tokens) + ")");
        check(r2.vision_seconds == 0.0, "r2 did not encode the covered image (no Vision time)");
        const Turn r2_cold =
            run(engine, engine.prepare_continuation(image_prompt(image_a, question), appended),
                false, "r2 cold");
        check(r2_cold.path == PrefixReusePath::Root, "r2 cold starts from the root");
        check(r2_cold.vision_seconds > 0.0, "r2 cold encoded the image");
        check(r2.generated == r2_cold.generated,
              "(iii) a reused image run generates the cold run's tokens");

        // (iv) the same grid with different pixels shares every token id but not the content: the
        // digest refuses the resident state, so this turn starts from the root.
        const Turn r3 =
            run(engine, engine.prepare_continuation(image_prompt(image_b, question), appended),
                true, "r3 replaced");
        check(r3.path == PrefixReusePath::Root && r3.reused == 0,
              "(iv) a same-grid replacement does not reuse the resident image state");
        check(r3.vision_seconds > 0.0, "(iv) the replaced image was encoded from the root");
        const Turn r3_cold =
            run(engine, engine.prepare_continuation(image_prompt(image_b, question), appended),
                false, "r3 cold");
        check(r3.generated == r3_cold.generated,
              "(iv) the replaced image's request is deterministic");
    } catch (const std::exception& error) {
        std::printf("FAIL: unexpected exception: %s\n", error.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
