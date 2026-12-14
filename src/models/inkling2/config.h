#pragma once

#include "artifact/schema.h"
#include "models/inkling2/draft/config.h"
#include "models/load_options.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2 {

// Text component names an Inkling 2 artifact carries (tools/convert/inkling2.py). Nothing else
// selects this implementation; the Qwen registry does not know them.
inline constexpr std::string_view kTextArchitecture = "Inkling2LoopForCausalLM";
inline constexpr std::string_view kTextModelType    = "inkling2_loop_text";

// The model_type of the `vision` component's vision_config: the value parse_vision_config requires.
inline constexpr std::string_view kVisionModelType = "inkling2_vision";

// Sliding-window attention with static K/V convolutions (Local), or full attention with dynamic
// K/V convolutions and three attention-input queries (Global).
enum class LayerKind : std::uint8_t { Local, Global };

// One execution of a physical layer. The forward runs the visits in order: the prelude, the core
// layers once per pass, then the coda. Passes after the first reuse the core layers' weights with
// cross-pass messages and their own state slots; `slot` indexes the per-visit state (K/V and the
// four convolution tails) and does not follow the execution order. With the Logits loop contrast
// a reference coda follows (`reference`): the coda's layers again, on the state after the
// reference pass, with slots after all the others.
struct Visit {
    std::uint32_t layer = 0;
    std::uint32_t pass  = 1; // 1-based; layers outside the core run in pass 1
    std::uint32_t slot  = 0;
    LayerKind kind      = LayerKind::Local;
    bool messages       = false; // core layer in a pass after the first
    bool block_boundary = false; // layer % block_layers == 0: the input becomes a block source
    bool reference      = false; // a visit of the Logits loop contrast's reference coda
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0; // embedding rows (padded)
    std::uint32_t unpadded_vocab_size     = 0; // output head rows = logits
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;

    // Attention: the same head geometry in every layer.
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t relative_dim        = 0; // d_rel: relative-state width per query head
    std::uint32_t relative_extent     = 0; // global layers' relative-bias distance
    std::uint32_t sliding_window      = 0; // local window and local relative-bias distance
    float qk_clip_threshold           = 0;
    float relative_clip_threshold     = 0;
    std::uint32_t log_scaling_floor   = 0;
    float log_scaling_alpha           = 0;
    std::uint32_t conv_kernel         = 0; // short convolution taps

    // Mixture of experts: sigmoid router with a selection bias, no shared expert.
    std::uint32_t num_experts         = 0;
    std::uint32_t experts_per_token   = 0;
    std::uint32_t expert_intermediate = 0;
    float route_scale                 = 0;
    float gate_softcap                = 0;
    float up_softcap                  = 0;
    float final_logit_softcap         = 0;

    // Block attention residuals and the looped core [core_start, core_end).
    std::uint32_t block_layers = 0;
    std::uint32_t core_start   = 0;
    std::uint32_t core_end     = 0;
    std::uint32_t num_passes   = 0;
    std::uint32_t gate_rank    = 0; // message gate rank

    // EngineOptions::loop_contrast as applied (with_loop_contrast): mode Off when disabled.
    LoopContrastOptions contrast;

    std::vector<LayerKind> layer_types; // per physical layer
    std::vector<Visit> visits;          // execution order

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t relative_width() const noexcept {
        return std::uint64_t(num_attention_heads) * relative_dim;
    }

    [[nodiscard]] bool global(std::uint32_t layer) const {
        return layer_types.at(layer) == LayerKind::Global;
    }

    [[nodiscard]] bool core(std::uint32_t layer) const noexcept {
        return layer >= core_start && layer < core_end;
    }

    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_start; }

    // Relative-bias distance of a layer: the window for local layers, rel_extent for global ones.
    [[nodiscard]] std::uint32_t relative_bias_extent(std::uint32_t layer) const {
        return global(layer) ? relative_extent : sliding_window;
    }

    // Queries of the attention-input block residual: none for layer 0, 3 (Q, K, V) for a global
    // layer, 1 otherwise.
    [[nodiscard]] std::uint32_t attention_queries(std::uint32_t layer) const {
        return layer == 0 ? 0 : global(layer) ? 3 : 1;
    }
};

// The vision tower's geometry: the artifact's `vision` component, the checkpoint's `vision_config`.
// Four members keep this repository's names for the checkpoint's own: `depth` for
// num_hidden_layers, `num_heads` for num_attention_heads, `patch_size` for native_patch_size,
// `merge_size` for adapter_merge_size. Two of the checkpoint's members are checked and not kept in
// the struct: `model_type` must name this tower (kVisionModelType) and `projector_bias` accepts an
// absent or false member, the one value with an implementation, the merger's fc1 and fc2 carrying
// no bias; an artifact produced by the converter always stores the false member.
struct VisionConfig {
    // `depth` pre-LN blocks of axial attention and MLP over the patches, then the merger. The
    // attention geometry is the registered one, `num_heads` 16 heads of head_dim 64: hidden_size /
    // num_heads must divide exactly and be 64, the whole width the axial 2-D RoPE rotates, with no
    // partial rotation. The MLP's intermediate width is hidden_size * mlp_ratio (4096); the
    // checkpoint writes mlp_ratio as the real 4.0 and only an integral value has an implementation.
    std::uint32_t depth       = 0; // num_hidden_layers: 23
    std::uint32_t hidden_size = 0; // 1024
    std::uint32_t num_heads   = 0; // num_attention_heads: the registered 16, so head_dim 64
    std::uint32_t mlp_ratio   = 0; // 4
    float layer_norm_eps      = 0; // 1e-5, every LayerNorm of the tower and the merger

    // The patches and the adapter that turns merge_size * merge_size of them into one text token:
    // one frame's patch vector is 3 * patch_size * patch_size wide (1200, the width the released
    // tower's patch embedding is stacked at; the temporal size is the video stride and does not
    // widen one frame). posemb_grid_size is the side of the learned position-embedding grid
    // (32 by 32 rows), bilinearly interpolated to each image's patch grid. temporal_patch_size is
    // read here and stays the constant 2 of the single-frame path: an input of more than one frame
    // (video) is refused where the patches are prepared, not by this config. text_hidden_size is
    // checked against the Text component's hidden_size by parse_config, as the drafters' are.
    std::uint32_t patch_size          = 0; // native_patch_size: 20
    std::uint32_t merge_size          = 0; // adapter_merge_size: 2
    std::uint32_t posemb_grid_size    = 0; // 32
    std::uint32_t temporal_patch_size = 0; // 2
    std::uint32_t projection_hidden   = 0; // projection_hidden_dim: 4096, the merger's hidden width
    std::uint32_t text_hidden_size    = 0; // 2304, the width the merger projects its features to

    // The base of the axial 2-D RoPE frequencies: the component's `rope_parameters` member's
    // `rope_theta` when it carries one (its `rope_type` is axial), otherwise the tower's default of
    // 10000, which is what the released checkpoint uses because it has no `rope_parameters`.
    float rope_theta = 10000.0F;
};

struct Config {
    TextConfig text;
    std::optional<draft::DraftConfig> draft; // the `mtp` component, with the speculative backend
    std::optional<draft::DFlash2Config> dflash2; // the `dflash2` component, with its backend
    std::optional<VisionConfig> vision; // the `vision` component, with the tower: an artifact
                                        // without one has none, and parse_config refuses --vision
};

// The visits of `config` in execution order for its num_passes and contrast: parse_text_config
// fills TextConfig::visits with it, and a caller that lowers num_passes rebuilds them with it (the
// model with fewer passes of the core: the same weights and the same slots of the remaining
// visits).
[[nodiscard]] std::vector<Visit> visit_schedule(const TextConfig& config);

// `config` with the loop contrast `options` (EngineOptions::loop_contrast) and its schedule: a
// zero strength turns it off; otherwise the reference pass must precede the last pass and the
// strength be finite and positive (adaptive only with Logits).
[[nodiscard]] TextConfig with_loop_contrast(TextConfig config, const LoopContrastOptions& options);

// The Text component config: the checkpoint's text_config verbatim plus `architectures`
// (kTextArchitecture). Every member is read or checked against the one value this implementation
// supports; an unknown member is an error.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

// The `vision` component config: the checkpoint's vision_config, every member read or checked
// against the one value this implementation supports (an unknown member is an error): model_type
// checked against kVisionModelType, projector_bias absent or false (the converter always stores the
// false member), the registered attention geometry of 16 heads of the 64-wide head the axial 2-D
// RoPE rotates, temporal_patch_size the constant of the single-frame path, and rope_theta a
// positive real of the optional `rope_parameters`. text_hidden_size is compared with the Text
// component's hidden_size by parse_config, which knows both.
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value);

// The text component of an Inkling 2 artifact and, with options.speculative = Mtp, its `mtp`
// component (the DSpark drafter), with DFlash2 its `dflash2` component, and with options.vision its
// `vision` component; an artifact without that component refuses --vision.
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// Whether the artifact's Text component names this implementation (architecture and model_type).
[[nodiscard]] bool is_inkling2(const artifact::Directory& directory);

} // namespace ninfer::models::inkling2
