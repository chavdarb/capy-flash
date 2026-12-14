#pragma once

// The Inkling 2 Mini Vision prefill session (inkling2-vision-plan.md §2.5): the qwen mechanism
// (decision D1, duplicated per family) - one session per image-bearing request, owning the use
// spans of the prompt suffix, the lazy encode of each item into the workspace handoff, and the
// release of the host patch payloads after the tower consumed them.
//
// Chunking: prepare_chunk(begin, len) caps the chunk at the start of the following item, so a
// chunk starts at most one item's encode and never encodes two items. A run whose merged rows
// extend past the chunk end still straddles the boundary - normal, since the cap is the next
// item's start, not the nominal chunk boundary - and both chunks splice their own contiguous run
// of the item's rows from the handoff (execution/forward.h VisualSplice's row offset). An item
// whose rows extend past the chunk end keeps its handoff until the chunk covering the run's last
// token has run (the encoder may then overwrite it, ordered by the events below). A chunk that
// covers no run is ordinary text: the same forward call as without Vision.
//
// Tensor parallelism (decision D2): at tp 2 the rank holding the tower (`vision_rank`) encodes
// each item into its own handoff and records `encoded_`; the other rank waits on that event,
// copies the merged block into its own handoff and records `copied_`; the encoding rank waits on
// `copied_` before its next encode may overwrite its handoff. Each rank's text prefill reads its
// own copy in stream order. The ordering is qwen3_5/execution/vision.cpp:617-641, and the splice
// that reads the handoff is execution/forward.h's VisualSplice parameter (M6).
//
// The admission math in front of the session is host-only (no device): the control plan of a
// prepared prompt's images, the suffix use spans (a run covered by the reused prefix is skipped
// only when the resident identity carries the same image digest, grid and span, so a covered image
// is never encoded and a different image never reuses its columns), the chunk projection the
// scheduler prices, and the payload accounting (PrefillWork's vision_items/vision_patches). The
// per-item ceiling is `--max-vision-tokens` clamped to
// frontend::kMaximumVisionItemMergedTokens: the deviation from the flag's promise is
// under-permission only (image.h).

#include "core/device.h"
#include "core/tensor.h"
#include "models/inkling2/config.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/program/vision_control.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2::detail {

// The startup Vision workspace of one rank (the qwen VisionWorkspacePlan of the same family,
// startup.h): the encoder rank's region is its encode peak followed by the item output handoff;
// the receiving rank's region is the handoff alone (offset 0). `max_merged_tokens` is the clamped
// per-item ceiling the whole plan is sized for.
struct VisionWorkspacePlan {
    std::int32_t output_hidden         = 0; // the merger's text width: one merged row
    std::uint32_t max_merged_tokens    = 0;
    std::size_t encode_peak_bytes      = 0; // VisionEncoder::workspace_bytes at the ceiling
    std::size_t handoff_offset_bytes   = 0; // the handoff region, after the encode region
    std::size_t handoff_capacity_bytes = 0; // output_hidden * max_merged_tokens * 2
    std::size_t capacity_bytes         = 0; // the whole region this rank allocates
};

// The two plans of one rank set (pure host math; `encode_peak_bytes` is
// VisionEncoder::workspace_bytes at `max_merged_tokens`): the encoding rank runs the tower in the
// workspace prefix and hands the merged rows to the aligned region behind it; the receiving rank
// only ever holds the handoff. Handoff regions start 256-byte aligned so a device-to-device copy
// of any merged row range is aligned.
[[nodiscard]] VisionWorkspacePlan plan_vision_workspace(std::int32_t output_hidden,
                                                        std::uint32_t max_merged_tokens,
                                                        std::size_t encode_peak_bytes);
[[nodiscard]] VisionWorkspacePlan receiver_vision_workspace(std::int32_t output_hidden,
                                                            std::uint32_t max_merged_tokens);

// One suffix item: the token span [begin, end) of its placeholder run in the prompt (end
// exclusive), which item of the prepared prompt it is, and - once the materialization built the
// control tables - which entry of the built control describes it.
struct VisionUseSpan {
    std::uint32_t begin               = 0;
    std::uint32_t end                 = 0;
    std::uint32_t prepared_item_index = 0;
    std::uint32_t control_index       = 0;
};

// A prepared prompt's images as the control machinery sees them: the validated item geometries
// (grids and canonical packed payload ranges) and the plan built from them. The geometry is kept
// with the plan because the resource transaction rebuilds the suffix's tables from it
// (build_vision_control), exactly like qwen's PreparedPromptData-backed VisionControlPlan.
struct VisionPromptPlan {
    std::vector<VisionItemGeometry> geometry;
    VisionControlPlan plan;
};

// The request's Vision prefill: the prompt plan (until the resource transaction builds this
// suffix's control), the suffix use spans, and the widest merged item the session may encode.
struct VisionPrefillPlan {
    std::shared_ptr<const VisionPromptPlan> prompt_plan;
    std::shared_ptr<const VisionControl> control; // built at transaction start, from the first use
    std::vector<VisionUseSpan> uses;
    std::size_t max_merged_count = 0;
};

// One prefill chunk as the session hands it to the forward: `length` tokens to run (the nominal
// chunk capped at the next item's start), the active item's control and merged rows - its
// placeholder run starts at prompt token `run_begin` - or a plain text chunk with a null control
// and empty embeddings.
struct VisionChunk {
    std::int32_t length              = 0;
    std::uint32_t run_begin          = 0;
    const VisionItemControl* control = nullptr;
    // The active item's merged rows [text_hidden, merged] in each rank's handoff, bound per rank
    // (rank 1's entry empty at tp 1).
    std::array<Tensor, 2> embeddings{};
};

// The configured per-item merged-token ceiling of one Engine: options.max_vision_tokens clamped
// to frontend::kMaximumVisionItemMergedTokens (4096). The clamp is the under-permission-only rule
// of image.h: a request asking for a larger ceiling is served the model's 4096, never a grid past
// the registered extents.
[[nodiscard]] std::uint32_t vision_item_token_ceiling(const EngineOptions& options) noexcept;

// The images of a prepared prompt as the control tables see them: the grids and the canonical
// packed payload ranges, cross-checked against the payloads and the placeholder runs. Throws
// std::invalid_argument naming the first disagreement (a missing payload, a payload that is not
// the grid's patch rows, runs that are not the prompt's placeholder runs in order, an item whose
// run length is not its merged count, or a run past `prompt_tokens`). `max_merged_tokens` is the
// Engine's configured per-item ceiling (`vision_item_token_ceiling`, already clamped to the
// registered bound): an item past it is refused here, at planning/admission, instead of inside
// the resource transaction after a lane is occupied. frontend::plan_vision_control's own extent
// errors propagate.
[[nodiscard]] VisionPromptPlan plan_prompt_vision(const PreparedPromptData& prompt,
                                                  const VisionConfig& config,
                                                  std::uint32_t max_merged_tokens);

// Whether the image records admit reusing `frontier` tokens of the resident sequence: the prompt
// covers exactly as many image runs as the resident does below the frontier, each with the same
// content digest, grid and placeholder span, and no run is split by the frontier
// (begin < frontier < end), which the session cannot express because it encodes whole items. A
// prompt that covers no image covers nothing and is admitted only for a resident that also covers
// none: token ids alone cannot say whether a placeholder run holds image columns, so a token-level
// prompt (prepare_tokens, which carries no image records) never reuses an image-bearing resident. A
// text-only prompt on both sides is admitted trivially; an image run starting exactly at the
// frontier is not covered yet. This is the image part of admission's base comparison: a false
// answer refuses the source rather than reaching vision_uses's named refusals.
[[nodiscard]] bool vision_prefix_admits(const PreparedPromptData& prompt,
                                        std::span<const VisionItem> resident_images,
                                        std::uint32_t frontier) noexcept;

// The suffix use spans of `prompt_plan` against a reused prefix. A covered image run
// (end <= reuse_base) is skipped only when `resident_images` carries the same content digest, grid
// and placeholder span at that item position (frontend::same_vision_identity); a mismatch throws
// std::logic_error because admission must have refused that base first, so a token-only splice is
// never reached. A frontier strictly inside a run (begin < reuse_base < end) is refused by name
// (std::invalid_argument): the prefix fixed part of the run's columns from a state whose image
// cannot be replaced. A frontier at or before the first used run's begin keeps every item. An empty
// result (and no plan) when no item survives. The plan carries the prompt plan and the widest used
// item.
[[nodiscard]] std::optional<VisionPrefillPlan>
vision_uses(const PreparedPromptData& prompt, std::shared_ptr<const VisionPromptPlan> prompt_plan,
            std::uint32_t reuse_base, std::span<const VisionItem> resident_images);

// The prefill chunk count the session's cap rule will take over the suffix, the exact feature the
// scheduler prices: the same walk prepare_chunk() performs (a chunk ends at the next item's run
// start). With no uses it is the ordinary `1 + (suffix - 1) / chunk`.
[[nodiscard]] std::uint64_t project_prefill_chunks(std::uint32_t reuse_base,
                                                   std::uint32_t prompt_tokens,
                                                   std::uint32_t prefill_chunk,
                                                   std::span<const VisionUseSpan> uses);

// The payload work of the used items (PrefillWork's vision_items and vision_patches): each used
// item counted once with its P_sub patch rows.
[[nodiscard]] std::pair<std::uint64_t, std::uint64_t>
vision_prefill_work(const PreparedPromptData& prompt, const VisionConfig& config,
                    std::span<const VisionUseSpan> uses);

// One rank's view of a Vision prefill (the qwen VisionRank, D1): its device, its Vision
// workspace and plan, and the encoder - present exactly on the rank that holds the tower
// (execution/Parameters::vision is absent on the receiver, load/sharding.h).
struct VisionRank {
    DeviceContext* device = nullptr;
    DeviceSpan workspace;
    const VisionWorkspacePlan* plan         = nullptr;
    const execution::VisionEncoder* encoder = nullptr;
};

// Encodes each suffix item once, lazily, when the prefill walk first reaches its run, and hands
// the merged rows to the forward for as many chunks as the run spans. `prompt` must outlive the
// session: encoded payloads are released through it. `handoff_peak_bytes` (Program-owned) records
// the widest handoff this Program has copied, like qwen's vision_handoff_peak_bytes.
class VisionPrefillSession {
public:
    // tp 1: one rank, the encoder.
    VisionPrefillSession(const VisionConfig& config, const VisionRank& rank,
                         PreparedPromptData& prompt, VisionPrefillPlan plan,
                         std::size_t& handoff_peak_bytes);
    // tp 2: rank 0 and rank 1; `vision_rank` (0 or 1) holds the tower.
    VisionPrefillSession(const VisionConfig& config, const VisionRank& rank0,
                         const VisionRank& peer, int vision_rank, PreparedPromptData& prompt,
                         VisionPrefillPlan plan, std::size_t& handoff_peak_bytes);

    VisionPrefillSession(const VisionPrefillSession&)            = delete;
    VisionPrefillSession& operator=(const VisionPrefillSession&) = delete;

    // The chunk to run at prompt token `begin` with at most `nominal_length` tokens: the walk
    // above. Throws std::invalid_argument for an empty range or one outside the prompt, and
    // std::logic_error if the caps would make no forward progress.
    [[nodiscard]] VisionChunk prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length);

    // Drops the host payloads of the items encoded so far (the tower consumed them; the merged
    // rows stay in the handoff). The prompt keeps its structural identity, so a later chunk still
    // finds its item. Throws std::logic_error if a pending index names no payload slot, which no
    // session path can produce (the encode records an item before it releases it).
    void release_encoded_payloads();

    // The session's total encode time (the item timers), seconds.
    [[nodiscard]] double elapsed_seconds() const;

    [[nodiscard]] std::size_t active_handoff_bytes() const noexcept {
        return active_handoff_bytes_;
    }

private:
    VisionPrefillSession(const VisionConfig& config, const std::array<VisionRank, 2>& ranks,
                         bool tensor_parallel, int vision_rank, PreparedPromptData& prompt,
                         VisionPrefillPlan plan, std::size_t& handoff_peak_bytes);

    [[nodiscard]] static DeviceSpan encode_space(const VisionRank& rank);

    [[nodiscard]] Tensor bind_rank_output(int rank, std::size_t merged_tokens) const;
    void encode_on_ranks(const execution::VisionItemView& item, Tensor& rank0_output,
                         Tensor& peer_output);

    // ranks_[0] is rank 0 (the only rank at tp 1); ranks_[1] is rank 1 at tp 2.
    std::array<VisionRank, 2> ranks_;
    bool tensor_parallel_ = false;
    int vision_rank_      = 0;
    const VisionConfig& config_;
    PreparedPromptData& prompt_;
    VisionPrefillPlan plan_;
    std::size_t& handoff_peak_bytes_;
    // tp 2: `encoded_` belongs to the encoding rank's device and is recorded after an item's
    // encode; `copied_` belongs to the receiving rank's device and to its stream after the copy.
    std::optional<CudaCompletionEvent> encoded_;
    std::optional<CudaCompletionEvent> copied_;
    std::size_t next_use_ = 0;
    std::optional<std::uint32_t> active_item_;
    std::size_t active_handoff_bytes_ = 0;
    std::vector<std::uint32_t> encoded_payloads_pending_release_;
    std::vector<CudaEventTimer> timers_;
};

} // namespace ninfer::models::inkling2::detail
