#include "models/inkling2/load/bindings.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2::loading {
namespace {

// The exact logical name set of the tower for this config (weights.h names): six embeddings and
// norms, 18 parameters per layer, two projector matrices. The completeness check compares it with
// the `vision/` parameters of the artifact; the released tower's 422 tensors follow from its
// config (23 layers), they are not a constant here.
std::vector<std::string> expected_vision_names(const VisionConfig& config) {
    std::vector<std::string> names{
        "vision/patch_embedding",        "vision/position_embedding", "vision/class_embedding",
        "vision/cls_position_embedding", "vision/pre_norm_weight",    "vision/pre_norm_bias",
    };
    for (std::uint32_t layer = 0; layer < config.depth; ++layer) {
        const auto p = "vision/layers/" + std::to_string(layer) + "/";
        const auto a = p + "attention/";
        names.insert(names.end(),
                     {p + "norm1_weight", p + "norm1_bias", p + "norm2_weight", p + "norm2_bias"});
        for (const std::string_view role : {"query", "key", "value", "output"}) {
            names.push_back(a + std::string(role));
            names.push_back(a + std::string(role) + "_bias");
        }
        names.insert(names.end(), {p + "layerscale_1", p + "layerscale_2"});
        names.insert(names.end(),
                     {p + "mlp/fc1", p + "mlp/fc1_bias", p + "mlp/fc2", p + "mlp/fc2_bias"});
    }
    names.insert(names.end(), {"vision/merger/fc1", "vision/merger/fc2"});
    return names;
}

// The artifact's logical parameters with the `vision/` prefix, in name order.
std::set<std::string> stored_vision_names(const artifact::Directory& directory) {
    std::set<std::string> names;
    for (const auto& [name, binding] : directory.bindings) {
        if (name.starts_with("vision/")) { names.insert(name); }
    }
    return names;
}

// A name set the two sides must agree on, exactly; refuse the first difference in either
// direction by name.
void require_same_names(const std::set<std::string>& expected,
                        const std::set<std::string>& stored) {
    for (const auto& name : expected) {
        if (!stored.contains(name)) {
            throw artifact::ArtifactError(name + ": the vision component lacks this parameter");
        }
    }
    for (const auto& name : stored) {
        if (!expected.contains(name)) {
            throw artifact::ArtifactError(
                name + ": unexpected vision component parameter for this config");
        }
    }
}

} // namespace

VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config) {
    const auto h          = config.hidden_size;
    const auto f          = h * config.mlp_ratio;
    const auto posemb     = config.posemb_grid_size * config.posemb_grid_size;
    const auto patch_wide = 3U * config.patch_size * config.patch_size; // one RGB frame, weights.h
    const auto merge_wide = h * config.merge_size * config.merge_size;

    auto expected = expected_vision_names(config);
    std::set<std::string> expected_set(expected.begin(), expected.end());
    require_same_names(expected_set, stored_vision_names(bindings.binder.reader().directory()));

    VisionWeights out;
    const auto direct = [&](const char* name, artifact::Shape shape) {
        return bindings.direct(name, std::move(shape));
    };
    out.patch_embedding        = direct("vision/patch_embedding", {h, patch_wide});
    out.position_embedding     = direct("vision/position_embedding", {posemb, h});
    out.class_embedding        = direct("vision/class_embedding", {h});
    out.cls_position_embedding = direct("vision/cls_position_embedding", {h});
    out.pre_norm_weight        = direct("vision/pre_norm_weight", {h});
    out.pre_norm_bias          = direct("vision/pre_norm_bias", {h});

    out.layers.reserve(config.depth);
    for (std::uint32_t layer = 0; layer < config.depth; ++layer) {
        const auto p = "vision/layers/" + std::to_string(layer) + "/";
        const auto a = p + "attention/";
        VisionLayerWeights block;
        block.norm1_weight = direct((p + "norm1_weight").c_str(), {h});
        block.norm1_bias   = direct((p + "norm1_bias").c_str(), {h});
        block.norm2_weight = direct((p + "norm2_weight").c_str(), {h});
        block.norm2_bias   = direct((p + "norm2_bias").c_str(), {h});
        block.layerscale_1 = direct((p + "layerscale_1").c_str(), {h});
        block.layerscale_2 = direct((p + "layerscale_2").c_str(), {h});
        block.query        = direct((a + "query").c_str(), {h, h});
        block.query_bias   = direct((a + "query_bias").c_str(), {h});
        block.key          = direct((a + "key").c_str(), {h, h});
        block.key_bias     = direct((a + "key_bias").c_str(), {h});
        block.value        = direct((a + "value").c_str(), {h, h});
        block.value_bias   = direct((a + "value_bias").c_str(), {h});
        block.output       = direct((a + "output").c_str(), {h, h});
        block.output_bias  = direct((a + "output_bias").c_str(), {h});
        block.fc1          = direct((p + "mlp/fc1").c_str(), {f, h});
        block.fc1_bias     = direct((p + "mlp/fc1_bias").c_str(), {f});
        block.fc2          = direct((p + "mlp/fc2").c_str(), {h, f});
        block.fc2_bias     = direct((p + "mlp/fc2_bias").c_str(), {h});
        out.layers.push_back(block);
    }

    out.merger_fc1 = direct("vision/merger/fc1", {config.projection_hidden, merge_wide});
    out.merger_fc2 =
        direct("vision/merger/fc2", {config.text_hidden_size, config.projection_hidden});
    return out;
}

} // namespace ninfer::models::inkling2::loading
