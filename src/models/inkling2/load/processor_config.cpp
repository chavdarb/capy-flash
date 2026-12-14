#include "models/inkling2/load/processor_config.h"

#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/frontend/prompt_layout.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::inkling2::loading {
namespace {

using Json = nlohmann::json;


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

    require_string(root, "", "image_token", frontend::kImagePlaceholder);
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
    const std::int64_t tile = static_cast<std::int64_t>(frontend::tile_size(vision));
    if (const std::int64_t height = side("height"); height != tile) {
        reject(".image_processor.size.height",
               "must be the compiled tile of " + std::to_string(tile) + " pixels");
    }
    if (const std::int64_t width = side("width"); width != tile) {
        reject(".image_processor.size.width",
               "must be the compiled tile of " + std::to_string(tile) + " pixels");
    }
}

} // namespace ninfer::models::inkling2::loading
