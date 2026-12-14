#include "models/inkling2/program/vision_prefill.h"

#include "core/device_scope.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/frontend/prompt_layout.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2::detail {
namespace {

[[nodiscard]] std::size_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(what) + " exceeds the addressable extent");
    }
    return static_cast<std::size_t>(a * b);
}

const VisionItemControl& control_at(const VisionPrefillPlan& plan, std::uint32_t index) {
    if (plan.control == nullptr || index >= plan.control->items.size()) {
        throw std::logic_error("Vision use span names a control entry that was not built");
    }
    return plan.control->items[index];
}

} // namespace

namespace {

// Handoff regions begin on this boundary inside the rank's Vision workspace.
constexpr std::size_t kVisionHandoffAlign = 256;

[[nodiscard]] std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("Vision workspace alignment must be a power of two");
    }
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("Vision workspace extent overflow");
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

VisionWorkspacePlan plan_vision_workspace(std::int32_t output_hidden,
                                          std::uint32_t max_merged_tokens,
                                          std::size_t encode_peak_bytes) {
    VisionWorkspacePlan plan;
    plan.output_hidden        = output_hidden;
    plan.max_merged_tokens    = max_merged_tokens;
    plan.encode_peak_bytes    = encode_peak_bytes;
    plan.handoff_offset_bytes = align_up(encode_peak_bytes, kVisionHandoffAlign);
    plan.handoff_capacity_bytes =
        receiver_vision_workspace(output_hidden, max_merged_tokens).handoff_capacity_bytes;
    if (plan.handoff_offset_bytes >
        std::numeric_limits<std::size_t>::max() - plan.handoff_capacity_bytes) {
        throw std::overflow_error("Vision workspace extent overflow");
    }
    plan.capacity_bytes = plan.handoff_offset_bytes + plan.handoff_capacity_bytes;
    return plan;
}

VisionWorkspacePlan receiver_vision_workspace(std::int32_t output_hidden,
                                              std::uint32_t max_merged_tokens) {
    VisionWorkspacePlan plan;
    plan.output_hidden     = output_hidden;
    plan.max_merged_tokens = max_merged_tokens;
    // The receiver never runs the tower: its whole region is the handoff.
    plan.handoff_offset_bytes = 0;
    plan.handoff_capacity_bytes =
        checked_mul(static_cast<std::uint64_t>(output_hidden),
                    static_cast<std::uint64_t>(max_merged_tokens) * 2, "Vision item handoff");
    plan.capacity_bytes = plan.handoff_capacity_bytes;
    return plan;
}

std::uint32_t vision_item_token_ceiling(const EngineOptions& options) noexcept {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        options.max_vision_tokens.value_or(frontend::kMaximumVisionItemMergedTokens),
        frontend::kMaximumVisionItemMergedTokens));
}

VisionPromptPlan plan_prompt_vision(const PreparedPromptData& prompt, const VisionConfig& config,
                                    std::uint32_t max_merged_tokens) {
    if (prompt.vision_items.empty()) {
        throw std::invalid_argument("the prompt carries no Vision items");
    }
    if (prompt.image_placeholder_token < 0 ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument(
            "prepared Vision prompt is incomplete: every image needs its payload and the "
            "placeholder token id of its runs");
    }
    std::vector<frontend::VisionGrid> grids;
    grids.reserve(prompt.vision_items.size());
    for (const VisionItem& item : prompt.vision_items) { grids.push_back(item.grid); }
    // The runs the merged vectors splice into, re-checked against the prompt's token ids: one
    // ordered, non-overlapping run of exactly the grid's merged count per image, in prompt order
    // (frontend::image_token_runs refuses every other arrangement by name).
    const std::vector<frontend::ImageTokenRun> runs =
        frontend::image_token_runs(prompt.token_ids, prompt.image_placeholder_token, grids);
    const std::uint32_t features = frontend::patch_features(config);
    std::vector<VisionItemGeometry> geometry;
    geometry.reserve(prompt.vision_items.size());
    std::uint64_t patch_begin = 0;
    for (std::size_t i = 0; i < prompt.vision_items.size(); ++i) {
        const VisionItem& item     = prompt.vision_items[i];
        const std::uint64_t rows   = frontend::patch_row_count(config, item.grid);
        const std::uint64_t merged = frontend::merged_token_count(item.grid);
        // The registered bound (image.h): the tower's projection linears are sized for
        // 4 * kMaximumVisionItemMergedTokens patch rows, and the Engine's workspace for the
        // clamped ceiling at most, so an item past 4096 merged tokens has no execution at all.
        if (merged > frontend::kMaximumVisionItemMergedTokens) {
            throw std::invalid_argument(
                "Vision item exceeds the registered per-item merged-token bound");
        }
        // The configured ceiling (`--max-vision-tokens`, already clamped to the registered bound):
        // a lower option is the Engine's real workspace and admission has to refuse here by name,
        // not after the resource transaction occupied the lane.
        if (merged > max_merged_tokens) {
            throw std::invalid_argument(
                "Vision item exceeds the configured per-item merged-token ceiling of " +
                std::to_string(max_merged_tokens));
        }
        if (item.token_count != merged) {
            throw std::invalid_argument("Vision item run does not match its grid");
        }
        if (runs[i].item_index != i || runs[i].token_begin != item.token_begin ||
            runs[i].token_count != item.token_count) {
            throw std::invalid_argument("Vision item run moved between preparation and admission");
        }
        const auto& payload = prompt.media_payloads[i];
        if (!payload || payload->patches == nullptr || payload->patch_elements != rows * features) {
            throw std::invalid_argument("Vision item payload does not match its grid's patch rows");
        }
        if (patch_begin > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("packed Vision payload exceeds uint32 rows");
        }
        geometry.push_back(VisionItemGeometry{
            .grid        = item.grid,
            .patch_begin = static_cast<std::uint32_t>(patch_begin),
        });
        patch_begin += rows;
    }
    // plan_vision_control re-checks the canonical payload ranges, the segment extents and the
    // single-frame rule against the config (it throws std::invalid_argument / std::overflow_error).
    VisionControlPlan control_plan = plan_vision_control(geometry, config);
    return VisionPromptPlan{
        .geometry = std::move(geometry),
        .plan     = std::move(control_plan),
    };
}

bool vision_prefix_admits(const PreparedPromptData& prompt,
                          std::span<const VisionItem> resident_images,
                          std::uint32_t frontier) noexcept {
    const auto covering = [frontier](std::span<const VisionItem> items) {
        std::size_t count = 0;
        for (const VisionItem& item : items) {
            if (static_cast<std::uint64_t>(item.token_begin) + item.token_count > frontier) {
                break;
            }
            ++count;
        }
        return count;
    };
    const std::size_t covered = covering(prompt.vision_items);
    if (covered != covering(resident_images)) { return false; }
    for (std::size_t index = 0; index < covered; ++index) {
        if (!same_vision_identity(prompt.vision_items[index], resident_images[index])) {
            return false;
        }
    }
    for (const VisionItem& item : prompt.vision_items) {
        const std::uint64_t end = static_cast<std::uint64_t>(item.token_begin) + item.token_count;
        if (end <= frontier) { continue; }
        // The frontier ends inside this run (its start is below it): its prefix columns would be
        // fixed by the resident while the suffix must re-encode the whole image. No base can
        // express that. A run starting at or after the frontier is not covered yet.
        return item.token_begin >= frontier;
    }
    return true;
}

std::optional<VisionPrefillPlan> vision_uses(const PreparedPromptData& prompt,
                                             std::shared_ptr<const VisionPromptPlan> prompt_plan,
                                             std::uint32_t reuse_base,
                                             std::span<const VisionItem> resident_images) {
    if (!prompt_plan || prompt_plan->plan.items.empty()) { return std::nullopt; }
    if (prompt.vision_items.size() != prompt_plan->plan.items.size()) {
        throw std::invalid_argument("Vision plan does not describe the prepared prompt's items");
    }
    VisionPrefillPlan plan;
    plan.prompt_plan = std::move(prompt_plan);
    plan.uses.reserve(plan.prompt_plan->plan.items.size());
    std::uint32_t previous_end = 0;
    for (std::size_t i = 0; i < plan.prompt_plan->plan.items.size(); ++i) {
        const VisionItem& item    = prompt.vision_items[i];
        const std::uint32_t begin = item.token_begin;
        const std::uint32_t end   = item.token_begin + item.token_count;
        if (begin >= end || begin < previous_end) {
            throw std::invalid_argument("Vision suffix item spans are invalid or unordered");
        }
        if (end <= reuse_base) {
            // The resident prefix covers this image: it may be skipped only for the same image.
            // Admission refuses a base whose covered records differ, so a mismatch here is an
            // invariant violation, never a reason to splice the resident columns.
            if (i >= resident_images.size() || !same_vision_identity(item, resident_images[i])) {
                throw std::logic_error(
                    "Vision reuse covers an image whose identity does not match the resident");
            }
            previous_end = end;
            continue;
        }
        if (begin < reuse_base) {
            // The frontier falls strictly inside this image: the prefix fixed part of its run's
            // columns from a state whose image cannot be replaced. Refused by name.
            throw std::invalid_argument(
                "Vision reuse frontier falls inside an image placeholder run");
        }
        plan.uses.push_back(VisionUseSpan{
            .begin               = begin,
            .end                 = end,
            .prepared_item_index = static_cast<std::uint32_t>(i),
        });
        plan.max_merged_count =
            std::max(plan.max_merged_count,
                     static_cast<std::size_t>(plan.prompt_plan->plan.items[i].merged_count));
        previous_end = end;
    }
    if (plan.uses.empty()) { return std::nullopt; }
    return plan;
}

std::uint64_t project_prefill_chunks(std::uint32_t reuse_base, std::uint32_t prompt_tokens,
                                     std::uint32_t prefill_chunk,
                                     std::span<const VisionUseSpan> uses) {
    const std::uint32_t suffix = reuse_base < prompt_tokens ? prompt_tokens - reuse_base : 0U;
    if (suffix == 0) { return 0; }
    if (uses.empty()) {
        // The ordinary rule, identical to the text Program's service_work.
        return 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / prefill_chunk;
    }
    // The walk prepare_chunk() performs: every chunk ends by the start of the item that begins
    // within it, so a run that straddles the nominal chunk boundary splits the suffix.
    std::uint64_t chunks = 0;
    std::size_t next     = 0;
    std::uint32_t begin  = reuse_base;
    while (begin < prompt_tokens) {
        std::uint32_t end =
            std::min<std::uint64_t>(std::uint64_t(begin) + prefill_chunk, prompt_tokens);
        while (next < uses.size() && uses[next].end <= begin) { ++next; }
        if (next < uses.size() && uses[next].begin < end && next + 1U < uses.size()) {
            end = std::min(end, uses[next + 1U].begin);
        }
        if (end <= begin) { throw std::logic_error("projected Vision chunk made no progress"); }
        ++chunks;
        begin = end;
    }
    return chunks;
}

std::pair<std::uint64_t, std::uint64_t> vision_prefill_work(const PreparedPromptData& prompt,
                                                            const VisionConfig& config,
                                                            std::span<const VisionUseSpan> uses) {
    std::vector<bool> counted(prompt.vision_items.size(), false);
    std::uint64_t items   = 0;
    std::uint64_t patches = 0;
    for (const VisionUseSpan& use : uses) {
        if (use.prepared_item_index >= counted.size()) {
            throw std::logic_error("Vision prefill work names a missing item");
        }
        if (counted[use.prepared_item_index]) { continue; }
        counted[use.prepared_item_index] = true;
        ++items;
        patches +=
            frontend::patch_row_count(config, prompt.vision_items[use.prepared_item_index].grid);
    }
    return {items, patches};
}

// --------------------------------------------------------------------------- the session

DeviceSpan VisionPrefillSession::encode_space(const VisionRank& rank) {
    return DeviceSpan{rank.workspace.data, rank.plan->handoff_offset_bytes};
}

VisionPrefillSession::VisionPrefillSession(const VisionConfig& config, const VisionRank& rank,
                                           PreparedPromptData& prompt, VisionPrefillPlan plan,
                                           std::size_t& handoff_peak_bytes)
    : VisionPrefillSession(config, std::array<VisionRank, 2>{rank, VisionRank{}}, false, 0, prompt,
                           std::move(plan), handoff_peak_bytes) {}

VisionPrefillSession::VisionPrefillSession(const VisionConfig& config, const VisionRank& rank0,
                                           const VisionRank& peer, int vision_rank,
                                           PreparedPromptData& prompt, VisionPrefillPlan plan,
                                           std::size_t& handoff_peak_bytes)
    : VisionPrefillSession(config, std::array<VisionRank, 2>{rank0, peer}, true, vision_rank,
                           prompt, std::move(plan), handoff_peak_bytes) {}

VisionPrefillSession::VisionPrefillSession(const VisionConfig& config,
                                           const std::array<VisionRank, 2>& ranks,
                                           bool tensor_parallel, int vision_rank,
                                           PreparedPromptData& prompt, VisionPrefillPlan plan,
                                           std::size_t& handoff_peak_bytes)
    : ranks_(ranks), tensor_parallel_(tensor_parallel), vision_rank_(vision_rank), config_(config),
      prompt_(prompt), plan_(std::move(plan)), handoff_peak_bytes_(handoff_peak_bytes) {
    if (plan_.control == nullptr || plan_.control->items.empty() || plan_.uses.empty()) {
        throw std::invalid_argument("Vision prefill plan has no suffix item spans");
    }
    const int rank_count = tensor_parallel_ ? 2 : 1;
    if (!tensor_parallel_) { vision_rank_ = 0; }
    if (vision_rank_ < 0 || vision_rank_ >= rank_count) {
        throw std::invalid_argument("Vision encoding rank is outside the execution");
    }
    for (int rank = 0; rank < rank_count; ++rank) {
        const VisionRank& binding = ranks_[static_cast<std::size_t>(rank)];
        if (binding.device == nullptr || binding.plan == nullptr ||
            binding.workspace.data == nullptr ||
            binding.workspace.bytes < binding.plan->capacity_bytes || plan_.max_merged_count == 0 ||
            plan_.max_merged_count > binding.plan->max_merged_tokens) {
            throw std::invalid_argument("Vision prefill workspace plan is invalid");
        }
    }
    if (!ranks_[static_cast<std::size_t>(vision_rank_)].encoder) {
        throw std::invalid_argument("the Vision encoding rank holds no tower");
    }
    if (tensor_parallel_) {
        // The copy moves one item output from the encoding rank's handoff into the other's.
        const VisionWorkspacePlan& first  = *ranks_[0].plan;
        const VisionWorkspacePlan& second = *ranks_[1].plan;
        if (ranks_[0].device == ranks_[1].device || first.output_hidden != second.output_hidden ||
            first.max_merged_tokens != second.max_merged_tokens ||
            first.handoff_capacity_bytes != second.handoff_capacity_bytes) {
            throw std::invalid_argument("tensor-parallel Vision ranks disagree on the item output");
        }
        const VisionRank& encoder  = ranks_[static_cast<std::size_t>(vision_rank_)];
        const VisionRank& receiver = ranks_[static_cast<std::size_t>(1 - vision_rank_)];
        // Each event belongs to the device of the stream that records it; creating one makes its
        // device current, which the scope restores.
        const ScopedCurrentDevice restore;
        encoded_.emplace(*encoder.device);
        copied_.emplace(*receiver.device);
    }
    std::uint32_t previous_end = 0;
    std::optional<std::uint32_t> previous_item;
    for (const VisionUseSpan& use : plan_.uses) {
        if (use.begin >= use.end || use.begin < previous_end ||
            use.end > prompt_.token_ids.size()) {
            throw std::invalid_argument("Vision suffix item spans are invalid or unordered");
        }
        const VisionItemControl& control = control_at(plan_, use.control_index);
        if (use.prepared_item_index >= prompt_.vision_items.size() ||
            use.prepared_item_index >= prompt_.media_payloads.size() ||
            plan_.control->item_begin + use.control_index != use.prepared_item_index ||
            (previous_item && use.prepared_item_index <= *previous_item)) {
            throw std::invalid_argument("Vision suffix item indices are invalid or unordered");
        }
        const VisionItem& item = prompt_.vision_items[use.prepared_item_index];
        if (control.plan.merged_count != item.token_count ||
            use.begin + control.plan.merged_count != use.end) {
            throw std::invalid_argument("Vision suffix plan does not describe the prepared item");
        }
        if (control.plan.merged_count > plan_.max_merged_count) {
            throw std::invalid_argument("Vision suffix item exceeds its request workspace extent");
        }
        const std::uint64_t patch_elements = static_cast<std::uint64_t>(control.plan.patch_count) *
                                             frontend::patch_features(config_);
        const auto& payload = prompt_.media_payloads[use.prepared_item_index];
        bool handoff_fits   = true;
        for (int rank = 0; rank < rank_count; ++rank) {
            const Tensor output = bind_rank_output(rank, control.plan.merged_count);
            handoff_fits        = handoff_fits &&
                           output.bytes() <=
                               ranks_[static_cast<std::size_t>(rank)].plan->handoff_capacity_bytes;
        }
        if (!handoff_fits || !payload || payload->patch_elements != patch_elements) {
            throw std::invalid_argument("Vision suffix item storage has an invalid shape");
        }
        previous_end  = use.end;
        previous_item = use.prepared_item_index;
    }
    if (std::none_of(plan_.control->items.begin(), plan_.control->items.end(),
                     [&](const VisionItemControl& item) {
                         return item.plan.merged_count == plan_.max_merged_count;
                     })) {
        throw std::invalid_argument("Vision request workspace extent has no matching suffix item");
    }
    encoded_payloads_pending_release_.reserve(plan_.uses.size());
    timers_.reserve(plan_.uses.size());
}

Tensor VisionPrefillSession::bind_rank_output(int rank, std::size_t merged_tokens) const {
    const VisionRank& binding = ranks_[static_cast<std::size_t>(rank)];
    if (binding.plan == nullptr || binding.workspace.data == nullptr || merged_tokens == 0 ||
        merged_tokens > binding.plan->max_merged_tokens) {
        throw std::invalid_argument("Vision output binding exceeds its workspace plan");
    }
    const std::size_t bytes = checked_mul(static_cast<std::uint64_t>(binding.plan->output_hidden),
                                          merged_tokens * 2, "Vision item handoff");
    if (bytes > binding.plan->handoff_capacity_bytes) {
        throw std::logic_error("Vision output binding exceeds its handoff region");
    }
    return Tensor(
        static_cast<std::byte*>(binding.workspace.data) + binding.plan->handoff_offset_bytes,
        DType::BF16, {binding.plan->output_hidden, static_cast<std::int32_t>(merged_tokens)});
}

void VisionPrefillSession::encode_on_ranks(const execution::VisionItemView& item,
                                           Tensor& rank0_output, Tensor& peer_output) {
    const VisionRank& encoder  = ranks_[static_cast<std::size_t>(vision_rank_)];
    const VisionRank& receiver = ranks_[static_cast<std::size_t>(1 - vision_rank_)];
    Tensor& encoded            = vision_rank_ == 0 ? rank0_output : peer_output;
    const Tensor& received     = vision_rank_ == 0 ? peer_output : rank0_output;
    // Kernel launches, events and timers follow the current device (the qwen ordering authority,
    // qwen3_5/execution/vision.cpp:617-641).
    {
        const ScopedCurrentDevice restore(encoder.device->device);
        timers_.emplace_back(*encoder.device);
        timers_.back().start();
        encoder.encoder->encode(item, encoded, encode_space(encoder));
        timers_.back().record_stop();
        encoded_->record(encoder.device->stream);
    }
    {
        const ScopedCurrentDevice restore(receiver.device->device);
        encoded_->wait(receiver.device->stream);
        CUDA_CHECK(::ninfer::memcpy_device_async(received.data, encoded.data, encoded.bytes(),
                                                 receiver.device->stream));
        copied_->record(receiver.device->stream);
    }
    // The next item's encode overwrites the encoding rank's handoff only after the copy read it.
    const ScopedCurrentDevice restore(encoder.device->device);
    copied_->wait(encoder.device->stream);
}

VisionChunk VisionPrefillSession::prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length) {
    if (nominal_length == 0 || begin >= prompt_.token_ids.size()) {
        throw std::invalid_argument("Vision chunk range is empty or outside the prompt");
    }
    const std::uint64_t nominal_end64 =
        static_cast<std::uint64_t>(begin) + static_cast<std::uint64_t>(nominal_length);
    std::uint32_t end = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(nominal_end64, prompt_.token_ids.size()));

    while (next_use_ < plan_.uses.size() && plan_.uses[next_use_].end <= begin) { ++next_use_; }
    const VisionUseSpan* active = nullptr;
    if (next_use_ < plan_.uses.size() && plan_.uses[next_use_].begin < end) {
        active = &plan_.uses[next_use_];
        if (next_use_ + 1U < plan_.uses.size()) {
            end = std::min(end, plan_.uses[next_use_ + 1U].begin);
        }
    }
    if (end <= begin) { throw std::logic_error("Vision chunk cap made no forward progress"); }
    if (active == nullptr) {
        return VisionChunk{static_cast<std::int32_t>(end - begin), begin, nullptr, {}};
    }
    const VisionItemControl& control = control_at(plan_, active->control_index);
    Tensor output                    = bind_rank_output(0, control.plan.merged_count);
    std::array<Tensor, 2> embeddings{};
    embeddings[0]       = output;
    const bool encode   = !active_item_ || *active_item_ != active->prepared_item_index;
    const auto& payload = prompt_.media_payloads[active->prepared_item_index];
    if (encode && !payload) {
        // Production releases a chunk's payloads after the forward consumed the handoff, so a
        // later chunk of the same run reuses the active rows and must never re-encode; a session
        // that had to would be reading bytes its caller already dropped.
        throw std::logic_error("Vision item payload was released before its encode");
    }
    if (tensor_parallel_) {
        Tensor peer_output = bind_rank_output(1, control.plan.merged_count);
        embeddings[1]      = peer_output;
        if (encode) {
            const execution::VisionItemView item{payload->span(), &control};
            encode_on_ranks(item, output, peer_output);
        }
    } else if (encode) {
        const execution::VisionItemView item{payload->span(), &control};
        const VisionRank& rank = ranks_[0];
        const ScopedCurrentDevice restore(rank.device->device);
        timers_.emplace_back(*rank.device);
        timers_.back().start();
        rank.encoder->encode(item, output, encode_space(rank));
        timers_.back().record_stop();
    }
    if (encode) {
        active_item_          = active->prepared_item_index;
        active_handoff_bytes_ = output.bytes();
        handoff_peak_bytes_   = std::max(handoff_peak_bytes_, active_handoff_bytes_);
        encoded_payloads_pending_release_.push_back(active->prepared_item_index);
    }
    return VisionChunk{static_cast<std::int32_t>(end - begin), active->begin, &control, embeddings};
}

void VisionPrefillSession::release_encoded_payloads() {
    for (const std::uint32_t item_index : encoded_payloads_pending_release_) {
        if (item_index >= prompt_.media_payloads.size()) {
            throw std::logic_error("Vision payload release names a missing item");
        }
        prompt_.media_payloads[item_index].reset();
    }
    encoded_payloads_pending_release_.clear();
}

double VisionPrefillSession::elapsed_seconds() const {
    double milliseconds = 0.0;
    for (const CudaEventTimer& timer : timers_) { milliseconds += timer.elapsed_ms(); }
    return milliseconds / 1000.0;
}

} // namespace ninfer::models::inkling2::detail
