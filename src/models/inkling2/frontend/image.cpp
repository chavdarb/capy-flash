#include "models/inkling2/frontend/image.h"

#include "media/decode/decode.h"
#include "models/inkling2/frontend/prompt_layout.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::inkling2::frontend {
namespace {

using Json = nlohmann::json;

[[noreturn]] void throw_decode_error(const media::decode::Error& error) {
    switch (error.kind()) {
    case media::decode::ErrorKind::BudgetExceeded:
        throw ImageError(ImageErrorKind::BudgetExceeded, error.what());
    case media::decode::ErrorKind::InvalidInput:
        throw ImageError(ImageErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media decode error kind");
}

bool starts_with(std::span<const std::uint8_t> bytes, std::string_view magic) {
    if (bytes.size() < magic.size()) { return false; }
    for (std::size_t i = 0; i < magic.size(); ++i) {
        if (bytes[i] != static_cast<std::uint8_t>(magic[i])) { return false; }
    }
    return true;
}

// ---------------------------------------------------------------- processor config cross-check

constexpr std::string_view kResource           = "processor_config.json";
constexpr std::string_view kImageProcessorType = "Inkling2ImageProcessor";
constexpr std::string_view kProcessorClass     = "Inkling2Processor";

// The stored literal of the released checkpoints; it is the same double as 1 / 255.
constexpr double kRescaleFactor = 0.00392156862745098;

[[noreturn]] void reject(std::string_view field, std::string_view reason) {
    throw std::invalid_argument(std::string(kResource) + std::string(field) + ": " +
                                std::string(reason));
}

std::string field(std::string_view parent, std::string_view name) {
    return std::string(parent) + "." + std::string(name);
}

void reject_unknown(const Json& object, std::string_view parent,
                    std::initializer_list<std::string_view> required,
                    std::initializer_list<std::string_view> optional) {
    for (const auto& entry : object.items()) {
        const std::string& key = entry.key();
        bool ok                = false;
        for (const std::string_view name : required) { ok = ok || key == name; }
        for (const std::string_view name : optional) { ok = ok || key == name; }
        if (!ok) { reject(field(parent, key), "is not a member this front end reads"); }
    }
}

void require_flag(const Json& object, std::string_view parent, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key)) { reject(field(parent, key), "must be present and enabled"); }
    if (!object.at(key).is_boolean() || !object.at(key).get<bool>()) {
        reject(field(parent, key), "must be enabled for the compiled pixel pipeline");
    }
}

void require_string(const Json& object, std::string_view parent, std::string_view name,
                    std::string_view want) {
    const std::string key(name);
    if (!object.contains(key) || !object.at(key).is_string()) {
        reject(field(parent, key), "must be the string \"" + std::string(want) + "\"");
    }
    if (object.at(key).get<std::string>() != want) {
        reject(field(parent, key), "must be \"" + std::string(want) + "\" for the compiled path");
    }
}

// The optional geometry members the converter may emit: present means equal to the VisionConfig.
void require_equal_when_present(const Json& object, std::string_view parent, std::string_view name,
                                std::uint32_t want) {
    const std::string key(name);
    if (!object.contains(key)) { return; }
    if (!object.at(key).is_number_integer() ||
        object.at(key).get<std::int64_t>() != static_cast<std::int64_t>(want)) {
        reject(field(parent, key),
               "does not match the compiled Vision patch geometry of " + std::to_string(want));
    }
}

void require_half_triplet(const Json& object, std::string_view parent, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key) || !object.at(key).is_array() || object.at(key).size() != 3) {
        reject(field(parent, key), "must contain three values");
    }
    for (const Json& value : object.at(key)) {
        if (!value.is_number() || value.get<double>() != 0.5) {
            reject(field(parent, key),
                   "does not match the compiled normalization: only mean = std = 0.5 with "
                   "rescale 1/255 fuses into the one RN32((v - 127.5) / 127.5) path");
        }
    }
}

} // namespace

std::string_view image_format_name(ImageFormat format) noexcept {
    switch (format) {
    case ImageFormat::Png:
        return "PNG";
    case ImageFormat::Jpeg:
        return "JPEG";
    case ImageFormat::WebP:
        return "WebP";
    }
    return "unknown";
}

ImageFormat detect_image_format(std::span<const std::uint8_t> bytes) {
    if (bytes.empty()) { throw ImageError(ImageErrorKind::InvalidMedia, "image bytes are empty"); }
    static constexpr std::string_view kPngMagic = "\x89PNG\x0d\x0a\x1a\x0a";
    static constexpr std::string_view kRiff     = "RIFF";
    static constexpr std::string_view kWebpTag  = "WEBP";
    if (starts_with(bytes, kPngMagic)) { return ImageFormat::Png; }
    if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8) { return ImageFormat::Jpeg; }
    // 16 bytes is the shortest buffer this can read: RIFF (4) + size (4) + WEBP (4) + the chunk
    // fourcc (4). A buffer that stops inside the fourcc - a 12-byte "RIFF....WEBP" is a well-formed
    // prefix from an untrusted base64 string - has no fourcc to read and falls through to the
    // named refusal below.
    if (starts_with(bytes, kRiff) && bytes.size() >= 16 &&
        std::memcmp(bytes.data() + 8, kWebpTag.data(), 4) == 0) {
        // The three container forms the codec reads: VP8 (lossy), VP8L (lossless) and VP8X
        // (extended); anything else under the WEBP tag is refused by name.
        for (std::string_view chunk : {"VP8 ", "VP8L", "VP8X"}) {
            if (std::memcmp(bytes.data() + 12, chunk.data(), 4) == 0) { return ImageFormat::WebP; }
        }
    }
    throw ImageError(ImageErrorKind::InvalidMedia,
                     "unsupported image format: the Inkling 2 vision path decodes PNG, JPEG and "
                     "WebP only");
}

std::uint64_t decoded_pixels_bound_within_cap(const VisionConfig& config,
                                              std::uint64_t max_merged_tokens) {
    if (max_merged_tokens == 0 || config.patch_size == 0 || config.merge_size == 0) {
        throw ImageError(ImageErrorKind::BudgetExceeded,
                         "the decoder pixel bound needs a positive tile and ceiling");
    }
    // ceil(sqrt(max_merged_tokens)) with integer correction after the root.
    std::uint64_t tiles =
        static_cast<std::uint64_t>(std::sqrt(static_cast<long double>(max_merged_tokens)));
    while (tiles * tiles < max_merged_tokens) { ++tiles; }
    const std::uint64_t side = tiles + 1U;
    const std::uint64_t px   = static_cast<std::uint64_t>(tile_size(config));
    if (side > std::numeric_limits<std::uint64_t>::max() / side ||
        side * side > std::numeric_limits<std::uint64_t>::max() / (px * px == 0 ? 1 : px * px)) {
        throw std::overflow_error("decoder pixel bound exceeds uint64");
    }
    return side * side * px * px;
}

DecodedImage decode_image(const VisionConfig& config, std::span<const std::uint8_t> bytes,
                          std::uint64_t max_merged_tokens, std::uint64_t max_encoded_bytes) {
    (void)detect_image_format(bytes);
    // The cap ordering (image.h): the Policy refuses an oversized image through inspect_image()
    // before RGB8 is materialized, so no payload the ceiling refuses is ever sized.
    const media::decode::Policy policy{
        .max_bytes                = static_cast<std::size_t>(max_encoded_bytes),
        .max_decoded_pixels       = decoded_pixels_bound_within_cap(config, max_merged_tokens),
        .max_decoded_video_pixels = 0ULL, // an image path: no video frame is ever decoded
    };
    media::decode::Image decoded;
    try {
        (void)media::decode::inspect_image(bytes, policy);
        decoded = media::decode::decode_image(bytes, policy);
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    if (decoded.width <= 0 || decoded.height <= 0 || decoded.rgb.empty()) {
        throw ImageError(ImageErrorKind::InvalidMedia, "image contains no decoded frame");
    }
    return DecodedImage{
        .width  = static_cast<std::uint32_t>(decoded.width),
        .height = static_cast<std::uint32_t>(decoded.height),
        .rgb    = std::move(decoded.rgb),
    };
}

VisionGrid image_grid_within_cap(const VisionConfig& config, std::uint32_t height,
                                 std::uint32_t width, std::uint64_t max_merged_tokens) {
    if (max_merged_tokens == 0) {
        throw ImageError(ImageErrorKind::BudgetExceeded,
                         "the per-item Vision token ceiling must be positive");
    }
    const VisionGrid grid = image_grid(config, height, width);
    // The D7 refusal, before any payload is sized or allocated: an image past the ceiling is
    // rejected, never downscaled (downscaling deviates from the oracle).
    if (const std::uint64_t merged = merged_token_count(grid); merged > max_merged_tokens) {
        throw ImageError(ImageErrorKind::BudgetExceeded,
                         "image grid of " + std::to_string(grid.height) + " by " +
                             std::to_string(grid.width) +
                             " tiles exceeds the per-item Vision ceiling of " +
                             std::to_string(max_merged_tokens) +
                             " merged tokens: the request is refused, "
                             "not downscaled");
    }
    return grid;
}

PreparedPatches prepare_image_item(const VisionConfig& config, const RgbImage& image,
                                   std::uint64_t max_merged_tokens) {
    (void)image_grid_within_cap(config, image.height, image.width, max_merged_tokens);
    return prepare_image(config, image);
}

PreparedPatches prepare_encoded_image(const VisionConfig& config,
                                      std::span<const std::uint8_t> bytes,
                                      std::uint64_t max_merged_tokens,
                                      std::uint64_t max_encoded_bytes) {
    const DecodedImage image = decode_image(config, bytes, max_merged_tokens, max_encoded_bytes);
    // The grid check of image_grid_within_cap runs inside prepare_image_item, before the payload
    // it protects is allocated.
    return prepare_image_item(config, image.view(), max_merged_tokens);
}

void check_processor_config(std::string_view processor_config_json, const VisionConfig& vision) {
    Json root;
    try {
        root = Json::parse(processor_config_json);
        if (!root.is_object()) { throw std::invalid_argument("not a JSON object"); }
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed processor_config.json: " +
                                    std::string(error.what()));
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument("malformed processor_config.json: " +
                                    std::string(error.what()));
    }
    reject_unknown(root, "", {"image_processor", "image_token", "processor_class"}, {});

    require_string(root, "", "image_token", kImagePlaceholder);
    require_string(root, "", "processor_class", kProcessorClass);
    if (!root.contains("image_processor") || !root.at("image_processor").is_object()) {
        reject(".image_processor", "must be an object");
    }
    const Json& image = root.at("image_processor");
    reject_unknown(image, "image_processor",
                   {"do_convert_rgb", "do_normalize", "do_rescale", "image_mean",
                    "image_processor_type", "image_std", "rescale_factor", "size"},
                   {"patch_size", "merge_size", "temporal_patch_size"});

    require_string(image, "image_processor", "image_processor_type", kImageProcessorType);
    // All three flags are the compiled pipeline: do_rescale with do_normalize is exactly the
    // condition under which the oracle fuses them (image_processing_backends.py
    // _fuse_mean_std_and_rescale_factor), and do_convert_rgb is the RGB path above.
    require_flag(image, "image_processor", "do_convert_rgb");
    require_flag(image, "image_processor", "do_rescale");
    require_flag(image, "image_processor", "do_normalize");
    require_half_triplet(image, "image_processor", "image_mean");
    require_half_triplet(image, "image_processor", "image_std");
    if (!image.contains("rescale_factor") || !image.at("rescale_factor").is_number() ||
        image.at("rescale_factor").get<double>() != kRescaleFactor) {
        reject(".image_processor.rescale_factor",
               "does not match the compiled normalization of 1 / 255");
    }

    // The geometry the tower and this payload builder were compiled for.
    require_equal_when_present(image, "image_processor", "patch_size", vision.patch_size);
    require_equal_when_present(image, "image_processor", "merge_size", vision.merge_size);
    require_equal_when_present(image, "image_processor", "temporal_patch_size",
                               vision.temporal_patch_size);
    if (!image.contains("size") || !image.at("size").is_object()) {
        reject(".image_processor.size", "must be an object");
    }
    const Json& size = image.at("size");
    reject_unknown(size, "image_processor.size", {"height", "width"}, {});
    const auto side = [&](std::string_view name) {
        const std::string key(name);
        if (!size.contains(key) || !size.at(key).is_number_integer() ||
            size.at(key).get<std::int64_t>() <= 0) {
            reject(field("image_processor.size", name), "must be a positive integer");
        }
        return size.at(key).get<std::int64_t>();
    };
    // `size` is the tile, not a resize target: the compiled policy cuts the image into whole
    // tiles of merge_size * patch_size pixels with no interpolation (image_processing_
    // inkling2.py, tools/inkling2_vision/README.md answer (c)).
    const std::int64_t tile = static_cast<std::int64_t>(tile_size(vision));
    if (const std::int64_t height = side("height"); height != tile) {
        reject(".image_processor.size.height",
               "must be the compiled tile of " + std::to_string(tile) + " pixels");
    }
    if (const std::int64_t width = side("width"); width != tile) {
        reject(".image_processor.size.width",
               "must be the compiled tile of " + std::to_string(tile) + " pixels");
    }
}

} // namespace ninfer::models::inkling2::frontend
