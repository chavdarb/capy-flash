#include "models/inkling2/execution/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scaled_residual_add.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/vision_pos_embed.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::inkling2::execution {
namespace {

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a + b;
}

std::size_t align_up(std::size_t value, std::size_t alignment, const char* label) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("Vision ") + label +
                                    " alignment must be a power of two");
    }
    return checked_add(value, alignment - 1, label) & ~(alignment - 1);
}

std::int32_t extent(std::uint64_t value, const char* label) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string("Vision ") + label + " exceeds int32");
    }
    return static_cast<std::int32_t>(value);
}

constexpr std::size_t kWorkspaceAlignment = 256;

// tap()'s marker for a stage without a layer prefix.
constexpr std::uint32_t kStageHead = std::numeric_limits<std::uint32_t>::max();

// One item's workspace: `patches` payload rows, `merged` text tokens, `segment = 1 + patches`
// tower rows (the class token first; program/vision_control.h). The stage buffers all carry the
// full segment; only the payload, the posemb taps and the patchify output cover the `patches`
// sub-patch rows. Regions whose values are dead before the next stage begins share storage
// through builder scopes, as the Qwen tower does (models/qwen3_5/execution/vision.cpp); the
// per-projection Linear scratch is one region per phase, reused by every projection of the
// phase in stream order.
struct TowerLayout {
    TensorRegion rope_positions; // I32 [segment, 2]
    TensorRegion table_indices;  // I32 [4, patches], read as the control's [patches, 4] memory
    TensorRegion table_weights;  // FP32 [4, patches]
    TensorRegion payload;        // BF16 [3 * patch^2, patches]
    TensorRegion embed;          // BF16 [hidden, segment]: the "embed" stage
    TensorRegion state;          // BF16 [hidden, segment]: the residual stream
    TensorRegion norm;           // BF16 [hidden, segment]: ln_1 / ln_2 outputs
    TensorRegion query, key, value;
    TensorRegion attended;      // BF16 [hidden, segment]
    TensorRegion projected;     // aliases query: the attention module output
    TensorRegion up;            // BF16 [hidden * mlp_ratio, segment]
    TensorRegion down;          // BF16 [hidden, segment]: the MLP module output
    TensorRegion merger_hidden; // BF16 [projection_hidden, merged]
    LayoutRegion patch_scratch, attention_scratch, mlp_scratch, merger_scratch;
    std::size_t bytes = 0;
};

// Linear scratch for one projection over token counts in [min_T, max_T].
std::size_t projection_scratch(const VisionLinearParameters& p, std::int32_t min_T,
                               std::int32_t max_T) {
    return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                min_T, max_T);
}

TowerLayout build_layout(const VisionConfig& config, const VisionParameters& parameters,
                         std::uint64_t patches64, std::uint64_t merged64) {
    if (parameters.layers.empty()) {
        throw std::invalid_argument("vision tower needs at least one layer");
    }
    const auto patches = extent(patches64, "patch rows");
    const auto merged  = extent(merged64, "merged tokens");
    const auto h       = extent(config.hidden_size, "hidden size");
    const auto f       = extent(std::uint64_t(config.hidden_size) * config.mlp_ratio, "MLP width");
    const auto pw      = extent(3ULL * config.patch_size * config.patch_size, "patch width");
    const auto ph      = extent(config.projection_hidden, "projection hidden width");
    const auto segment = extent(std::uint64_t(patches) + 1ULL, "segment length");

    // One image of one tile is the smallest item: merge^2 payload rows and one merged token.
    const auto min_patches =
        extent(std::uint64_t(config.merge_size) * config.merge_size, "minimum patch rows");
    const auto min_segment = extent(std::uint64_t(min_patches) + 1ULL, "minimum segment");

    std::size_t attention_bytes =
        projection_scratch(parameters.patch_projection, min_patches, patches);
    attention_bytes =
        std::max(attention_bytes, projection_scratch(parameters.layers.front().attention_query,
                                                     min_segment, segment));
    for (const auto& layer : parameters.layers) {
        attention_bytes = std::max(attention_bytes,
                                   projection_scratch(layer.attention_key, min_segment, segment));
        attention_bytes = std::max(attention_bytes,
                                   projection_scratch(layer.attention_value, min_segment, segment));
        attention_bytes = std::max(
            attention_bytes, projection_scratch(layer.attention_output, min_segment, segment));
    }
    std::size_t mlp_bytes = 0, merger_bytes = projection_scratch(parameters.merger_fc1, 1, merged);
    merger_bytes = std::max(merger_bytes, projection_scratch(parameters.merger_fc2, 1, merged));
    for (const auto& layer : parameters.layers) {
        mlp_bytes = std::max(mlp_bytes, projection_scratch(layer.mlp_fc1, min_segment, segment));
        mlp_bytes = std::max(mlp_bytes, projection_scratch(layer.mlp_fc2, min_segment, segment));
    }

    LayoutBuilder builder;
    const auto scratch = [&](std::size_t bytes, const char* label) {
        // A borrowed WorkspaceArena needs backing even when this Op uses no scratch.
        return builder.add(std::max(std::size_t{1}, bytes), kWorkspaceAlignment, label);
    };
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, kWorkspaceAlignment, label);
    };

    TowerLayout out;
    // rope, embed and state sit outside every rewound scope: the input LayerNorm reads the
    // embedding and writes the state, and its contract keeps x and out disjoint; the state is the
    // residual stream through the last merger read. Everything else lives in a scope that rewinds
    // after the stage that frees it, so a Linear or attention scratch region never overlaps a
    // live operand (the attention projection aliases the dead query plane, the merger hidden its
    // dead MLP hidden, and the merger scratch is disjoint from the state it reads).
    out.rope_positions = add(DType::I32, {segment, 2}, "vision rope positions");
    out.embed          = add(DType::BF16, {h, segment}, "vision embeddings");
    out.state          = add(DType::BF16, {h, segment}, "vision residual");
    {
        auto embedding_scope = builder.scope();
        out.payload          = add(DType::BF16, {pw, patches}, "vision payload rows");
        out.table_indices    = add(DType::I32, {4, patches}, "vision posemb taps");
        out.table_weights    = add(DType::FP32, {4, patches}, "vision posemb weights");
        out.patch_scratch    = scratch(attention_bytes, "vision patchify scratch");
    }
    {
        auto tower_scope      = builder.scope();
        out.norm              = add(DType::BF16, {h, segment}, "vision layer norm");
        out.query             = add(DType::BF16, {h, segment}, "vision query");
        out.key               = add(DType::BF16, {h, segment}, "vision key");
        out.value             = add(DType::BF16, {h, segment}, "vision value");
        out.attended          = add(DType::BF16, {h, segment}, "vision attended");
        out.up                = add(DType::BF16, {f, segment}, "vision MLP hidden");
        out.down              = add(DType::BF16, {h, segment}, "vision MLP output");
        out.attention_scratch = scratch(attention_bytes, "vision attention scratch");
        out.mlp_scratch       = scratch(mlp_bytes, "vision MLP scratch");
        Tensor merger_hidden(nullptr, DType::BF16, {ph, merged});
        if (merger_hidden.bytes() > out.up.region.bytes) {
            throw std::logic_error("vision merger hidden does not fit the MLP hidden storage");
        }
        out.merger_hidden = TensorRegion{
            .region =
                LayoutRegion{out.up.region.offset, merger_hidden.bytes(), kWorkspaceAlignment},
            .dtype = DType::BF16,
            .shape = {ph, merged, 1, 1},
        };
        out.merger_scratch = scratch(merger_bytes, "vision merger scratch");
        // out_proj runs after the attention read every plane of query, so its output reuses it.
        Tensor projected(nullptr, DType::BF16, {h, segment});
        out.projected = TensorRegion{
            .region = LayoutRegion{out.query.region.offset, projected.bytes(), kWorkspaceAlignment},
            .dtype  = DType::BF16,
            .shape  = {h, segment, 1, 1},
        };
    }
    out.bytes = builder.finish(1, "vision tower workspace");
    return out;
}

void copy_host(const void* src, Tensor& dst, cudaStream_t stream) {
    if (dst.bytes() == 0) { return; }
    CUDA_CHECK(cudaMemcpyAsync(dst.data, src, dst.bytes(), cudaMemcpyHostToDevice, stream));
}

unsigned char* add_columns(void* base, std::int32_t columns, std::int32_t hidden) {
    // The class column of the segment: hidden BF16 wide, so skipping it keeps every 256-byte
    // alignment the Linears need (the offset is hidden * 2 bytes, a multiple of 256 for a
    // 16-byte-multiple hidden).
    return static_cast<unsigned char*>(base) +
           checked_mul(std::size_t(columns), std::size_t(hidden), "class column offset") * 2;
}

} // namespace

VisionEncoder::VisionEncoder(DeviceContext& device, const Model& model,
                             const VisionParameters& parameters)
    : device_(device),
      config_(model.config().vision ? *model.config().vision
                                    : throw std::invalid_argument(
                                          "vision encoder needs a Model with a Vision config")),
      parameters_(parameters) {
    if (config_.hidden_size != std::uint32_t(parameters.hidden()) ||
        config_.depth != parameters.layers.size()) {
        throw std::invalid_argument("vision encoder parameters disagree with the model config");
    }
}

std::size_t VisionEncoder::workspace_bytes(const VisionConfig& config,
                                           const VisionParameters& parameters,
                                           std::uint32_t max_merged_tokens) {
    if (max_merged_tokens == 0) {
        throw std::invalid_argument("Vision workspace extent must be positive");
    }
    const auto merge2 = std::uint64_t(config.merge_size) * config.merge_size;
    return build_layout(config, parameters, checked_mul(max_merged_tokens, merge2, "patch extent"),
                        max_merged_tokens)
        .bytes;
}

void VisionEncoder::encode(const VisionItemView& item, Tensor& output, DeviceSpan workspace,
                           VisionStageSink* sink) const {
    if (item.control == nullptr) { throw std::invalid_argument("Vision item control is null"); }
    const VisionItemControl& control = *item.control;
    const auto merge2                = std::uint64_t(config_.merge_size) * config_.merge_size;
    const auto patch_width           = std::uint64_t(config_.patch_size) * config_.patch_size * 3;
    if (control.plan.patch_count == 0 || control.plan.merged_count == 0 ||
        control.plan.segment_length != control.plan.patch_count + 1 ||
        std::uint64_t(control.plan.patch_count) !=
            std::uint64_t(control.plan.merged_count) * merge2 ||
        item.patches.size() != std::size_t(control.plan.patch_count) * patch_width) {
        throw std::invalid_argument("Vision item does not match the tower config");
    }
    if (control.rope_positions.size() != std::size_t(control.plan.segment_length) * 2 ||
        control.table_indices.size() != std::size_t(control.plan.patch_count) * 4 ||
        control.table_weights.size() != std::size_t(control.plan.patch_count) * 4) {
        throw std::invalid_argument("Vision item control tables are incomplete");
    }
    if (output.dtype != DType::BF16 || !output.is_contiguous() || output.data == nullptr ||
        output.ne[0] != extent(config_.text_hidden_size, "text hidden") ||
        output.ne[1] != static_cast<std::int32_t>(control.plan.merged_count) || output.ne[2] != 1 ||
        output.ne[3] != 1) {
        throw std::invalid_argument("Vision output must be contiguous BF16 [text_hidden, merged]");
    }
    const auto patches       = control.plan.patch_count;
    const auto merged        = control.plan.merged_count;
    const TowerLayout layout = build_layout(config_, parameters_, patches, merged);
    if (layout.bytes > workspace.bytes || workspace.data == nullptr) {
        throw std::invalid_argument("Vision workspace is too small for this item");
    }

    const auto tap = [&](const char* stage, std::uint32_t layer, const Tensor& value) {
        if (sink == nullptr) { return; }
        // The stage name must outlive the view: the conditional's common type is string_view, so
        // binding it straight to the temporary string would leave a dangling name.
        const std::string owned =
            layer == kStageHead ? std::string(stage)
                                : (std::string("layer") + std::to_string(layer) + "_" + stage);
        const std::string_view name(owned);
        if (sink->wants(name)) { sink->capture(name, value, device_.stream); }
    };

    cudaStream_t stream = device_.stream;
    const auto h        = extent(config_.hidden_size, "hidden size");
    const auto segment  = extent(control.plan.segment_length, "segment length");
    const auto n        = extent(patches, "patch rows");
    const auto v        = extent(merged, "merged tokens");
    const auto v_heads  = extent(config_.hidden_size / config_.num_heads, "head width");
    const auto heads    = extent(config_.num_heads, "heads");

    Tensor rope_positions = layout.rope_positions.bind(workspace);
    Tensor table_indices  = layout.table_indices.bind(workspace);
    Tensor table_weights  = layout.table_weights.bind(workspace);
    Tensor payload        = layout.payload.bind(workspace);
    Tensor embed          = layout.embed.bind(workspace);
    Tensor state          = layout.state.bind(workspace);
    Tensor norm           = layout.norm.bind(workspace);
    Tensor query          = layout.query.bind(workspace);
    Tensor key            = layout.key.bind(workspace);
    Tensor value          = layout.value.bind(workspace);
    Tensor attended       = layout.attended.bind(workspace);
    Tensor projected      = layout.projected.bind(workspace);
    Tensor up             = layout.up.bind(workspace);
    Tensor down           = layout.down.bind(workspace);
    Tensor merger_hidden  = layout.merger_hidden.bind(workspace);

    const auto project = [&](const Tensor& x, const VisionLinearParameters& p, Tensor& out,
                             const LayoutRegion& scratch_region) {
        WorkspaceArena scratch(scratch_region.bind(workspace));
        ops::linear(x, p.weight, out, p.policy, scratch, stream);
    };
    // Every biased tower projection (q/k/v, out, fc1, fc2) adds its bias to the FP32 accumulator
    // before the one BF16 output cast, as the oracle's F.linear(x, w, b) does. linear->add_bias
    // rounds twice; on the pinned CPU torch 2.15.0 the two forms differ on 29% of elements at
    // rel L2 2.9e-3 (plan 2.2, R2), above this tower's 2e-3 stage gate. add_bias stays only for
    // the CLS row, whose operand the oracle itself rounds before the add.
    const auto project_biased = [&](const Tensor& x, const VisionLinearParameters& p,
                                    const Tensor& bias, Tensor& out,
                                    const LayoutRegion& scratch_region) {
        WorkspaceArena scratch(scratch_region.bind(workspace));
        ops::linear(x, p.weight, bias, out, p.policy, scratch, stream);
    };

    // The embedding stage: patchify the payload rows into the segment behind the class column,
    // add the interpolated position table in place, then prepend the class token. The payload is
    // already row-major [patches, patch_width], so the [patch_width, patches] view is zero-copy,
    // and the patchify linear carries no bias (weights.h).
    // The control table is token-major (rope_positions[t] = (row, col), the golden's [T,2] layout
    // and plan 2.4), while the rope Op's 2-D storage is axis-major:
    // positions[axis * tokens + token], the convention of the shipped Vision2D kernel and every
    // 2-D/3-D caller (the [T,2] shape labels the extents, not the scalar order). Reorder on the
    // host; the extents are 2 * segment ints.
    std::vector<std::int32_t> rope_axis_major(static_cast<std::size_t>(2) * segment);
    for (std::int32_t token = 0; token < segment; ++token) {
        rope_axis_major[std::size_t(token)] = control.rope_positions[std::size_t(2) * token];
        rope_axis_major[std::size_t(segment) + token] =
            control.rope_positions[std::size_t(2) * token + 1];
    }
    copy_host(rope_axis_major.data(), rope_positions, stream);
    copy_host(item.patches.data(), payload, stream);
    copy_host(control.table_indices.data(), table_indices, stream);
    copy_host(control.table_weights.data(), table_weights, stream);
    {
        Tensor patches_view(static_cast<unsigned char*>(embed.data) + std::size_t(h) * 2,
                            DType::BF16, {h, n});
        project(payload, parameters_.patch_projection, patches_view, layout.patch_scratch);
        // The learned table's [rows, hidden] storage read as the Op's [hidden, rows] view, as
        // the Qwen tower does; the taps are the control's [patches, 4] memory under the Op's
        // [4, patches] logical view.
        Tensor position_table = parameters_.position_embedding.reshape(
            {h, extent(std::uint64_t(config_.posemb_grid_size) * config_.posemb_grid_size,
                       "posemb rows")});
        ops::vision_pos_embed_add(position_table, table_indices, table_weights, patches_view,
                                  stream);
        // The class token: its learned embedding plus its dedicated position vector, one BF16
        // add (the oracle's `class_embedding + cls_position_embedding`).
        const std::size_t class_bytes = std::size_t(h) * 2;
        if (parameters_.class_embedding.bytes() != class_bytes ||
            parameters_.cls_position_embedding.ne[0] != h) {
            throw std::invalid_argument("vision class token operands disagree with the config");
        }
        CUDA_CHECK(cudaMemcpyAsync(embed.data, parameters_.class_embedding.data, class_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        Tensor class_column(embed.data, DType::BF16, {h, 1});
        ops::add_bias(parameters_.cls_position_embedding, class_column, stream);
    }
    tap("embed", kStageHead, embed);

    // The tower's only input norm; there is no post-tower norm (README answer (f)). eps is the
    // config's, not Qwen's 1e-6.
    ops::layer_norm(embed, parameters_.pre_norm_weight, parameters_.pre_norm_bias,
                    config_.layer_norm_eps, state, stream);
    tap("prenorm", kStageHead, state);

    const float scale = static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(config_.hidden_size / config_.num_heads)));
    for (std::size_t layer = 0; layer < parameters_.layers.size(); ++layer) {
        const auto& block = parameters_.layers[layer];
        const auto index  = static_cast<std::uint32_t>(layer);
        {
            ops::layer_norm(state, block.norm1_weight, block.norm1_bias, config_.layer_norm_eps,
                            norm, stream);
            tap("ln1", index, norm);
            // Three separate projections (one parent each) rather than a fused QKV: the tower's
            // converter stores every tensor verbatim, and prepare_linear_weight's rows need one
            // contiguous parent.
            project_biased(norm, block.attention_query, block.attention_query_bias, query,
                           layout.attention_scratch);
            project_biased(norm, block.attention_key, block.attention_key_bias, key,
                           layout.attention_scratch);
            project_biased(norm, block.attention_value, block.attention_value_bias, value,
                           layout.attention_scratch);
            Tensor q(query.data, DType::BF16, {v_heads, heads, segment});
            Tensor k(key.data, DType::BF16, {v_heads, heads, segment});
            Tensor t(value.data, DType::BF16, {v_heads, heads, segment});
            ops::rope(rope_positions, v_heads, config_.rope_theta, q, k, stream);
            Tensor attended_heads(attended.data, DType::BF16, {v_heads, heads, segment});
            ops::packed_softmax_attention(q, k, t, {v_heads, heads, heads}, scale,
                                          extent(control.plan.segment_length, "segment"),
                                          attended_heads, stream);
        }
        project_biased(attended, block.attention_output, block.attention_output_bias, projected,
                       layout.attention_scratch);
        tap("attn", index, projected);
        ops::scaled_residual_add(block.layerscale_1, state, projected, stream);
        {
            ops::layer_norm(state, block.norm2_weight, block.norm2_bias, config_.layer_norm_eps,
                            norm, stream);
            tap("ln2", index, norm);
            project_biased(norm, block.mlp_fc1, block.mlp_fc1_bias, up, layout.mlp_scratch);
        }
        ops::gelu(up, ops::GeluMode::Exact, stream);
        project_biased(up, block.mlp_fc2, block.mlp_fc2_bias, down, layout.mlp_scratch);
        tap("mlp", index, down);
        ops::scaled_residual_add(block.layerscale_2, state, down, stream);
        tap("out", index, state);
    }

    // The merger: four consecutive segment columns are one text token's merge block in the
    // payload's order (the identity patch_index), so the projector's [hidden * merge^2, merged]
    // input is the state after the class column, zero-copy (README answer (e)). No biases.
    {
        Tensor merged_in(add_columns(state.data, 1, h), DType::BF16,
                         {extent(std::uint64_t(config_.hidden_size) * merge2, "merge width"), v});
        if (!merged_in.is_contiguous()) {
            throw std::logic_error("vision merger input is not contiguous");
        }
        project(merged_in, parameters_.merger_fc1, merger_hidden, layout.merger_scratch);
        tap("merger_fc1", kStageHead, merger_hidden);
        ops::gelu(merger_hidden, ops::GeluMode::Exact, stream);
        tap("merger_gelu", kStageHead, merger_hidden);
        project(merger_hidden, parameters_.merger_fc2, output, layout.merger_scratch);
    }
    tap("merged", kStageHead, output);
}

} // namespace ninfer::models::inkling2::execution
