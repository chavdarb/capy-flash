#include "models/inkling2/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

// The reference derives the schedule from the layer index alone: every sixth layer attends over
// the whole context, the others over the sliding window.
constexpr std::uint32_t kGlobalLayerPeriod = 6;

// The Vision tower's attention geometry: 16 heads of a 64-wide head, the released tower's and the
// only one the registered attention and RoPE kernels implement. The width is the whole width its
// axial 2-D RoPE rotates.
constexpr std::uint32_t kVisionHeadCount = 16;
constexpr std::uint32_t kVisionHeadDim   = 64;

// The temporal patch size of the single-frame path: the tower's patch embedding is stacked for one
// frame (3 channels of patch_size by patch_size: 1200 on the released tower), so another temporal
// size names a tower with no implementation. An input of more than one frame (video) is refused
// where the patches are prepared.
constexpr std::uint32_t kVisionTemporalPatchSize = 2;

std::uint32_t dimension(const Json& config, const char* name) {
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError(std::string(name) + ": config dimension exceeds i32");
    }
    return static_cast<std::uint32_t>(n);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

// A member the reference reads but this implementation supports at one value only.
void fixed(const Json& config, const char* name, const Json& expected) {
    if (config.contains(name) && config.at(name) != expected) {
        throw ArtifactError(std::string(name) + ": supported value is " + expected.dump());
    }
}

void equal_dimension(const Json& config, const char* name, std::uint32_t expected) {
    if (config.contains(name) && dimension(config, name) != expected) {
        throw ArtifactError(std::string(name) + " must equal the attention geometry");
    }
}

} // namespace

std::vector<Visit> visit_schedule(const TextConfig& c) {
    std::vector<Visit> out;
    const auto visit = [&](std::uint32_t layer, std::uint32_t pass, std::uint32_t slot) {
        out.push_back(
            {layer, pass, slot, c.layer_types[layer], pass > 1, layer % c.block_layers == 0});
    };
    for (std::uint32_t layer = 0; layer < c.core_end; ++layer) { visit(layer, 1, layer); }
    for (std::uint32_t pass = 2; pass <= c.num_passes; ++pass) {
        for (std::uint32_t i = 0; i < c.core_layers(); ++i) {
            visit(c.core_start + i, pass, c.num_hidden_layers + (pass - 2) * c.core_layers() + i);
        }
    }
    for (std::uint32_t layer = c.core_end; layer < c.num_hidden_layers; ++layer) {
        visit(layer, 1, layer);
    }
    if (c.contrast.mode == LoopContrast::Logits) {
        const auto slots = static_cast<std::uint32_t>(out.size());
        for (std::uint32_t layer = c.core_end; layer < c.num_hidden_layers; ++layer) {
            visit(layer, 1, slots + layer - c.core_end);
            out.back().reference = true;
        }
    }
    return out;
}

TextConfig with_loop_contrast(TextConfig config, const LoopContrastOptions& options) {
    config.contrast = options;
    if (options.mode == LoopContrast::Off || options.strength == 0.0F) {
        config.contrast = {};
    } else if (!std::isfinite(options.strength) || options.strength < 0.0F ||
               options.reference_pass < 1 || options.reference_pass >= config.num_passes ||
               (options.adaptive && options.mode != LoopContrast::Logits)) {
        throw ArtifactError("loop contrast: the strength must be finite and positive, the "
                            "reference pass in [1, " +
                            std::to_string(config.num_passes - 1) +
                            "], adaptive only on the logits");
    }
    config.visits = visit_schedule(config);
    return config;
}

TextConfig parse_text_config(const Json& value) {
    artifact::require_members(value,
                              {"architectures",
                               "model_type",
                               "hidden_size",
                               "num_hidden_layers",
                               "vocab_size",
                               "unpadded_vocab_size",
                               "model_max_length",
                               "rms_norm_eps",
                               "num_attention_heads",
                               "num_key_value_heads",
                               "head_dim",
                               "d_rel",
                               "rel_extent",
                               "sliding_window_size",
                               "qk_l2_clip_threshold",
                               "rel_l2_clip_threshold",
                               "log_scaling_n_floor",
                               "log_scaling_alpha",
                               "sconv_kernel_size",
                               "n_routed_experts",
                               "num_experts_per_tok",
                               "intermediate_size",
                               "route_scale",
                               "mlp_gate_softcap",
                               "mlp_up_softcap",
                               "final_logit_softcapping",
                               "n_layers_per_attn_res_block",
                               "loop_config"},
                              {"torch_dtype", "q_bias", "o_bias", "use_value_norm_no_gamma",
                               "attn_res_normalize_values", "n_shared_experts", "use_gate_bias",
                               "scoring_func", "swa_head_dim", "swa_num_attention_heads",
                               "swa_num_key_value_heads", "local_layer_ids", "layer_types"},
                              "Inkling 2 text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1 || names[0] != std::string(kTextArchitecture) ||
        value.at("model_type") != std::string(kTextModelType)) {
        throw ArtifactError("text component is not " + std::string(kTextArchitecture) + "/" +
                            std::string(kTextModelType));
    }
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.vocab_size              = dimension(value, "vocab_size");
    out.unpadded_vocab_size     = dimension(value, "unpadded_vocab_size");
    out.max_position_embeddings = dimension(value, "model_max_length");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    out.num_attention_heads     = dimension(value, "num_attention_heads");
    out.num_key_value_heads     = dimension(value, "num_key_value_heads");
    out.head_dim                = dimension(value, "head_dim");
    out.relative_dim            = dimension(value, "d_rel");
    out.relative_extent         = dimension(value, "rel_extent");
    out.sliding_window          = dimension(value, "sliding_window_size");
    out.qk_clip_threshold       = positive_float(value, "qk_l2_clip_threshold");
    out.relative_clip_threshold = positive_float(value, "rel_l2_clip_threshold");
    out.log_scaling_floor       = dimension(value, "log_scaling_n_floor");
    out.log_scaling_alpha       = positive_float(value, "log_scaling_alpha");
    out.conv_kernel             = dimension(value, "sconv_kernel_size");
    out.num_experts             = dimension(value, "n_routed_experts");
    out.experts_per_token       = dimension(value, "num_experts_per_tok");
    out.expert_intermediate     = dimension(value, "intermediate_size");
    out.route_scale             = positive_float(value, "route_scale");
    out.gate_softcap            = positive_float(value, "mlp_gate_softcap");
    out.up_softcap              = positive_float(value, "mlp_up_softcap");
    out.final_logit_softcap     = positive_float(value, "final_logit_softcapping");
    out.block_layers            = dimension(value, "n_layers_per_attn_res_block");

    const auto& loop = value.at("loop_config");
    artifact::require_members(loop, {"core_start", "core_end", "num_passes", "gate_rank"},
                              {"is_varloop"}, "Inkling 2 loop_config");
    fixed(loop, "is_varloop", false);
    out.core_start = dimension(loop, "core_start");
    out.core_end   = dimension(loop, "core_end");
    out.num_passes = dimension(loop, "num_passes");
    out.gate_rank  = dimension(loop, "gate_rank");

    fixed(value, "torch_dtype", "bfloat16");
    fixed(value, "q_bias", false);
    fixed(value, "o_bias", false);
    fixed(value, "use_value_norm_no_gamma", true);
    fixed(value, "attn_res_normalize_values", true);
    fixed(value, "n_shared_experts", 0);
    fixed(value, "use_gate_bias", true);
    fixed(value, "scoring_func", "sigmoid");
    equal_dimension(value, "swa_head_dim", out.head_dim);
    equal_dimension(value, "swa_num_attention_heads", out.num_attention_heads);
    equal_dimension(value, "swa_num_key_value_heads", out.num_key_value_heads);

    if (out.unpadded_vocab_size > out.vocab_size) {
        throw ArtifactError("unpadded_vocab_size exceeds vocab_size");
    }
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    if (out.experts_per_token > out.num_experts) {
        throw ArtifactError("selected experts exceed expert count");
    }
    if (out.core_start % out.block_layers || out.core_end % out.block_layers ||
        out.core_start >= out.core_end || out.core_end > out.num_hidden_layers) {
        throw ArtifactError("the looped core must be whole attention-residual blocks inside the "
                            "layers, after the first block");
    }

    Json local_ids = Json::array(), layer_names = Json::array();
    for (std::uint32_t layer = 0; layer < out.num_hidden_layers; ++layer) {
        const bool global = (layer + 1) % kGlobalLayerPeriod == 0;
        out.layer_types.push_back(global ? LayerKind::Global : LayerKind::Local);
        layer_names.push_back(global ? "hybrid" : "hybrid_sliding");
        if (!global) { local_ids.push_back(layer); }
    }
    fixed(value, "local_layer_ids", local_ids);
    fixed(value, "layer_types", layer_names);
    out.visits = visit_schedule(out);
    return out;
}

VisionConfig parse_vision_config(const Json& value) {
    artifact::require_members(value,
                              {"model_type", "hidden_size", "num_hidden_layers",
                               "num_attention_heads", "mlp_ratio", "layer_norm_eps",
                               "native_patch_size", "adapter_merge_size", "posemb_grid_size",
                               "temporal_patch_size", "projection_hidden_dim", "text_hidden_size"},
                              {"projector_bias", "rope_parameters"}, "Inkling 2 vision config");
    if (value.at("model_type") != std::string(kVisionModelType)) {
        throw ArtifactError("vision component is not " + std::string(kVisionModelType));
    }
    VisionConfig out;
    out.depth               = dimension(value, "num_hidden_layers");
    out.hidden_size         = dimension(value, "hidden_size");
    out.num_heads           = dimension(value, "num_attention_heads");
    out.mlp_ratio           = dimension(value, "mlp_ratio");
    out.layer_norm_eps      = positive_float(value, "layer_norm_eps");
    out.patch_size          = dimension(value, "native_patch_size");
    out.merge_size          = dimension(value, "adapter_merge_size");
    out.posemb_grid_size    = dimension(value, "posemb_grid_size");
    out.temporal_patch_size = dimension(value, "temporal_patch_size");
    out.projection_hidden   = dimension(value, "projection_hidden_dim");
    out.text_hidden_size    = dimension(value, "text_hidden_size");
    // Only an integral mlp_ratio has an implementation: the MLP's intermediate width is
    // hidden_size * mlp_ratio, the checkpoint writes the real 4.0 and the converter stores the
    // integer, so the integer read above is the contract.
    if (out.hidden_size % out.num_heads) {
        throw ArtifactError("vision hidden_size must be a multiple of the attention heads");
    }
    if (out.hidden_size / out.num_heads != kVisionHeadDim) {
        throw ArtifactError("vision head_dim must be " + std::to_string(kVisionHeadDim) +
                            ": the axial 2-D RoPE rotates the whole head width and no other is "
                            "registered");
    }
    if (out.num_heads != kVisionHeadCount) {
        throw ArtifactError("vision tower must have " + std::to_string(kVisionHeadCount) +
                            " attention heads: the registered attention and RoPE geometries are " +
                            std::to_string(kVisionHeadCount) + " heads of " +
                            std::to_string(kVisionHeadDim));
    }
    // Two mechanisms, in this order: the dimension() read of this member above already refuses a
    // real 2.0, and fixed() then pins the integer to the single-frame constant.
    fixed(value, "temporal_patch_size", kVisionTemporalPatchSize);
    // The bias-free projector is the only one with an implementation: the merger's fc1 and fc2
    // carry no bias tensors. The converter refuses a checkpoint with biases, and its stored member
    // is checked here too.
    fixed(value, "projector_bias", false);
    // The released checkpoint carries no rope_parameters and the reference's own defaults are the
    // axial type with theta 10000; a stored member must name the same mathematics.
    if (value.contains("rope_parameters")) {
        const auto& rope = value.at("rope_parameters");
        artifact::require_members(rope, {}, {"rope_theta", "rope_type"},
                                  "Inkling 2 vision rope_parameters");
        fixed(rope, "rope_type", "axial");
        if (rope.contains("rope_theta")) { out.rope_theta = positive_float(rope, "rope_theta"); }
    }
    return out;
}

bool is_inkling2(const artifact::Directory& directory) {
    const auto found = directory.components.find("text");
    if (found == directory.components.end()) { return false; }
    const auto& config = found->second.config;
    const auto names   = config.find("architectures");
    const auto type    = config.find("model_type");
    return names != config.end() && names->is_array() && names->size() == 1 &&
           (*names)[0] == std::string(kTextArchitecture) && type != config.end() &&
           *type == std::string(kTextModelType);
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        Config out{with_loop_contrast(parse_text_config(directory.component("text").config),
                                      options.loop_contrast),
                   std::nullopt, std::nullopt, std::nullopt};
        // An artifact without the selected drafter decodes without it; --spec auto chooses between
        // the two and needs both.
        const bool paired = options.speculative == SpeculativeBackend::Auto;
        if (paired &&
            (!directory.components.contains("mtp") || !directory.components.contains("dflash2"))) {
            throw ArtifactError("--spec auto needs an artifact with both drafters (the mtp and "
                                "dflash2 components)");
        }
        if ((options.speculative == SpeculativeBackend::Mtp || paired) &&
            directory.components.contains("mtp")) {
            out.draft = draft::parse_draft_config(directory.component("mtp").config, out.text);
        }
        if ((options.speculative == SpeculativeBackend::DFlash2 || paired) &&
            directory.components.contains("dflash2")) {
            out.dflash2 =
                draft::parse_dflash2_config(directory.component("dflash2").config, out.text);
        }
        // --vision: the tower of an artifact that carries one. An artifact without the component
        // has no Vision, and startup refuses it there, as a Qwen artifact without Vision does.
        if (options.vision) {
            if (!directory.components.contains("vision")) {
                throw ArtifactError("--vision needs the vision component: reconvert the "
                                    "checkpoint with tools/convert/inkling2.py and include the "
                                    "vision component");
            }
            out.vision = parse_vision_config(directory.component("vision").config);
            if (out.vision->text_hidden_size != out.text.hidden_size) {
                throw ArtifactError("text_hidden_size must be the Text component's hidden_size");
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Inkling 2 config: ") + error.what());
    }
}

} // namespace ninfer::models::inkling2
