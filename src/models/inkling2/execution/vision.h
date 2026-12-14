#pragma once

// The Inkling 2 Mini Vision tower forward for the one device that holds it (load/sharding.h).
// One item - a single image's payload rows and its control tables - runs the whole tower:
// patchify, the posemb bilinear add, the class-token prepend, the input LayerNorm, `depth`
// pre-LN blocks of axial attention and MLP with LayerScale residuals, and the bias-free merger
// (execution/vision_parameters.h; the stage order and rounding seams are pinned per
// tools/inkling2_vision/README.md answers (a)-(g)). One image is one attention segment of
// `1 + P_sub` rows: the class token attends in every layer and leaves only at the merger.
//
// This is the single-rank encoder; the prefill session that drives it, the tp 2 handoff of the
// merged rows to the other rank and the Engine wiring are M7. The tower's D=64 axial-rope and
// packed-attention kernels are the two pinned pending kernels (src/ops/wrapper/rope.cpp,
// src/ops/softmax_attention/dense/packed): an encode of a real item throws there until that GPU
// work lands; the composition, workspaces and every other Op are complete.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/inkling2/config.h"
#include "models/inkling2/execution/vision_parameters.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/vision_control.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace ninfer::models::inkling2::execution {

// One tower item as the encoder receives it: the image's `P_sub` payload rows of
// `3 * patch_size^2` BF16 bit patterns in the merge-block order the tower reads them (the
// processor's tile split, program/vision_control.h), and the image's control tables.
struct VisionItemView {
    std::span<const std::uint16_t> patches;
    const VisionItemControl* control = nullptr;
};

// Optional observation of the tower's materialized stages, for numerical qualification only
// (the session path passes nullptr and pays nothing). Named stage points: "embed" (the class
// token and the posemb-added patches, before the input norm), "prenorm", per layer "layer<N>_ln1",
// "layer<N>_attn" (the attention module output), "layer<N>_ln2", "layer<N>_mlp" (the MLP module
// output) and "layer<N>_out" (the LayerScale sum), and "merger_fc1", "merger_gelu", "merged".
// The LayerScale products are not stages: `scaled_residual_add` fuses them (README answer (b)).
// capture() may synchronize the stream to read `value` (the test copies it to the host); the
// encoder never overwrites a captured buffer before capture returns.
class VisionStageSink {
public:
    virtual ~VisionStageSink()                                                            = default;
    [[nodiscard]] virtual bool wants(std::string_view name) const                         = 0;
    virtual void capture(std::string_view name, const Tensor& value, cudaStream_t stream) = 0;
};

class VisionEncoder {
public:
    // Requires a Model loaded with --vision and the tower resident on `device`.
    VisionEncoder(DeviceContext& device, const Model& model, const VisionParameters& parameters);

    // Workspace bytes for one encode of an item with at most `max_merged_tokens` merged tokens
    // (its payload extent is then `merge_size^2 * max_merged_tokens`). The layout grows
    // monotonically with the extents, so this bounds every smaller item.
    [[nodiscard]] static std::size_t workspace_bytes(const VisionConfig& config,
                                                     const VisionParameters& parameters,
                                                     std::uint32_t max_merged_tokens);

    // Runs the tower on the device's stream. `output` is a caller-owned contiguous BF16
    // [text_hidden_size, merged_count] tensor disjoint from `workspace`. Throws
    // std::invalid_argument when the item, the output or the workspace does not match the config.
    void encode(const VisionItemView& item, Tensor& output, DeviceSpan workspace,
                VisionStageSink* sink = nullptr) const;

private:
    DeviceContext& device_;
    const VisionConfig& config_;
    const VisionParameters& parameters_;
};

} // namespace ninfer::models::inkling2::execution
