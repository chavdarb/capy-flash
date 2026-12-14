#include "models/inkling2/execution/vision_parameters.h"

#include "core/weight_view.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace ninfer::models::inkling2::execution {
namespace {

std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("vision dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

class PrepareVision {
public:
    PrepareVision(const Model& model, int device) : model_(model), device_(device) {}

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_projection       = linear(w.patch_embedding);
        out.position_embedding     = tensor(w.position_embedding);
        out.class_embedding        = tensor(w.class_embedding);
        out.cls_position_embedding = tensor(w.cls_position_embedding);
        out.pre_norm_weight        = tensor(w.pre_norm_weight);
        out.pre_norm_bias          = tensor(w.pre_norm_bias);
        out.layers.reserve(w.layers.size());
        for (const auto& layer : w.layers) { out.layers.push_back(layer_weights(layer)); }
        out.merger_fc1 = linear(w.merger_fc1);
        out.merger_fc2 = linear(w.merger_fc2);
        return out;
    }

private:
    // A contiguous BF16 parameter as a Tensor with ne = the logical shape reversed.
    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id, device_);
        const auto& shape = bound.view.shape;
        if (shape.empty() || shape.size() > 4) {
            throw std::invalid_argument(bound.name + ": vision parameter rank is not 1-4");
        }
        std::array<std::int32_t, 4> ne{1, 1, 1, 1};
        for (std::size_t i = 0; i < shape.size(); ++i) {
            ne[i] = extent(shape[shape.size() - 1 - i]);
        }
        return weight_tensor(bound.view, {ne[0], ne[1], ne[2], ne[3]});
    }

    // The tower's parameters carry no linear Use (weights.h): the projection is prepared from the
    // bound view with the tower's only policy, A16Only.
    VisionLinearParameters linear(WeightId id) const {
        const auto& bound = model_.weight(id, device_);
        return ops::prepare_linear_weight(ops::WeightInput{.weight = bound.view,
                                                           .policy = ops::LinearPolicy::A16Only,
                                                           .activation_input_divisor = {}});
    }

    VisionLayerParameters layer_weights(const VisionLayerWeights& w) const {
        VisionLayerParameters out;
        out.norm1_weight          = tensor(w.norm1_weight);
        out.norm1_bias            = tensor(w.norm1_bias);
        out.norm2_weight          = tensor(w.norm2_weight);
        out.norm2_bias            = tensor(w.norm2_bias);
        out.layerscale_1          = tensor(w.layerscale_1);
        out.layerscale_2          = tensor(w.layerscale_2);
        out.attention_query       = linear(w.query);
        out.attention_query_bias  = tensor(w.query_bias);
        out.attention_key         = linear(w.key);
        out.attention_key_bias    = tensor(w.key_bias);
        out.attention_value       = linear(w.value);
        out.attention_value_bias  = tensor(w.value_bias);
        out.attention_output      = linear(w.output);
        out.attention_output_bias = tensor(w.output_bias);
        out.mlp_fc1               = linear(w.fc1);
        out.mlp_fc1_bias          = tensor(w.fc1_bias);
        out.mlp_fc2               = linear(w.fc2);
        out.mlp_fc2_bias          = tensor(w.fc2_bias);
        return out;
    }

    const Model& model_;
    int device_;
};

} // namespace

VisionParameters prepare_vision_parameters(const Model& source, int device) {
    if (!source.weights().vision) {
        throw std::invalid_argument("vision parameters need a Model loaded with --vision");
    }
    return PrepareVision(source, device).vision(*source.weights().vision);
}

} // namespace ninfer::models::inkling2::execution
