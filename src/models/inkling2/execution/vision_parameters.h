#pragma once

// Native operands of the Inkling 2 Mini Vision tower for one device (weights.h names the logical
// parameters; tools/convert/inkling2.py stores every tower tensor verbatim: stored BF16, one
// parent each, no linear Use). The projection parameters carry no activation permission in the
// artifact, so they are prepared A16Only from their bound views - the tower's activations are
// always BF16 (execution/vision.h). Every other parameter is a contiguous Tensor whose ne order
// is the logical shape reversed.

#include "core/tensor.h"
#include "models/inkling2/model.h"
#include "ninfer/ops/weight_input.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::inkling2::execution {

using VisionLinearParameters = ops::SingleProjectionWeight;

struct VisionLayerParameters {
    Tensor norm1_weight, norm1_bias;   // BF16 [H]
    Tensor norm2_weight, norm2_bias;   // BF16 [H]
    Tensor layerscale_1, layerscale_2; // BF16 [H], the LayerScale gammas

    // The tower keeps q, k, v and output as separate parents: four projections of width H, each
    // with its BF16 [H] bias.
    VisionLinearParameters attention_query, attention_key, attention_value, attention_output;
    Tensor attention_query_bias, attention_key_bias, attention_value_bias, attention_output_bias;

    VisionLinearParameters mlp_fc1, mlp_fc2; // [F,H] and [H,F]
    Tensor mlp_fc1_bias, mlp_fc2_bias;       // BF16 [F] and [H]
};

struct VisionParameters {
    // Patchify is the tower's only wide projection: [H, 3*patch^2] over the payload rows, no bias
    // (the payload already carries the normalized pixels). The position table is the
    // vision_pos_embed_add operand: a BF16 [D, rows] view of the learned posemb_grid^2 rows.
    VisionLinearParameters patch_projection;
    Tensor position_embedding;             // BF16 [H, posemb_grid^2]
    Tensor class_embedding;                // BF16 [H]
    Tensor cls_position_embedding;         // BF16 [H]
    Tensor pre_norm_weight, pre_norm_bias; // BF16 [H], the tower's only input norm (no post norm)

    std::vector<VisionLayerParameters> layers; // depth of the tower

    // The bias-free projector (the converter refuses a checkpoint with biases). Its input width
    // is H * merge^2, read from the weight: the four merge-block sub-patches per text token.
    VisionLinearParameters merger_fc1, merger_fc2;

    [[nodiscard]] std::int32_t hidden() const { return patch_projection.weight.n; }

    [[nodiscard]] std::int32_t patch_width() const { return patch_projection.weight.k; }

    [[nodiscard]] std::int32_t text_hidden() const { return merger_fc2.weight.n; }
};

// Cold native preparation of the tower of one device; every address borrows the source Model.
// Requires a Model loaded with --vision (weights.h vision).
[[nodiscard]] VisionParameters prepare_vision_parameters(const Model& source, int device);

} // namespace ninfer::models::inkling2::execution
