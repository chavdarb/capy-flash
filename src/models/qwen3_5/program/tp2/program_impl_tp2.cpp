// The two-device (tp 2) parts of ProgramImpl (program_impl.h): its construction, rank 1's runtime,
// the KV/StateImage mirrors, the mailbox probe and step-down, and the vocabulary-split scoring
// head. The constructor (program_impl.cpp) calls construct_tensor_parallel() and
// bind_tensor_parallel_execution() at its tp 2 steps.

#include "models/qwen3_5/program/program_impl.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/qwen3_5/execution/tp2/workspace_split.h"
#include "models/qwen3_5/program/tp2/captured_transport.h"
#include "models/qwen3_5/program/tp2/eager_transport.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

namespace {

// The mailbox slots. Every captured exchange of a round is a [hidden, columns] BF16 activation
// whose columns are at most (K+1) per request: the verification forward's 128, and the split
// DFlash2 drafter's layer sums over its K+1 block columns. The ordinary slot carries one request's
// exchange, hidden x (K+1); with `batch` the wide slots (PeerMailbox, WIDE SLOTS) carry a full
// batch of `max_concurrency` requests, so the batched rounds stay on the mailbox instead of the
// staged copies inside the same graph: without P2P the mailbox beats the staged copies at these
// widths (tools/tp2/mailbox_probe.cu). Returns the wide slot's bytes, 0 for none.
std::size_t tp2_mailbox_wide_slot_bytes(std::size_t request_bytes, std::uint32_t max_concurrency) {
    return max_concurrency > 1 ? request_bytes * max_concurrency : 0;
}

// Bytes of the next GEMM's weights one decode exchange prefetches into L2 (PeerMailbox,
// set_l2_prefetch): about what the DRAM moves during the exchange's PCIe round trip.
// NINFER_TP_EXCHANGE_PREFETCH_KIB overrides it, 0 turns the prefetch off.
std::size_t tp2_exchange_prefetch_bytes() {
    constexpr std::size_t kDefaultKib = 12288;
    const char* env                   = std::getenv("NINFER_TP_EXCHANGE_PREFETCH_KIB");
    if (env == nullptr || *env == '\0') { return kDefaultKib << 10; }
    char* end               = nullptr;
    const unsigned long kib = std::strtoul(env, &end, 10);
    if (*end != '\0' || kib > (1UL << 20)) {
        throw std::invalid_argument(
            "NINFER_TP_EXCHANGE_PREFETCH_KIB: expected KiB in [0, 1048576]");
    }
    return static_cast<std::size_t>(kib) << 10;
}

// CUDA execution errors that leave the context/process unusable (the CUDA headers mark these as
// requiring process termination). A diagnostic or setup call returning one must not be cleared and
// recovered as if it were a capability or allocation failure.
bool fatal_cuda_execution_error(cudaError_t status) noexcept {
    switch (status) {
    case cudaErrorECCUncorrectable:
    case cudaErrorNvlinkUncorrectable:
    case cudaErrorContained:
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchTimeout:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
    case cudaErrorTensorMemoryLeak:
    case cudaErrorMpsClientTerminated:
    case cudaErrorExternalDevice:
        return true;
    default:
        return false;
    }
}

std::string cuda_status_text(cudaError_t status) {
    return std::string(cudaGetErrorName(status)) + ": " + cudaGetErrorString(status);
}

// A probe failure that must escape the mailbox setup fallback.
class FatalMailboxCudaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void check_probe_allocation(cudaError_t status, const char* what) {
    if (status == cudaSuccess) { return; }
    const std::string message = std::string(what) + " failed: " + cuda_status_text(status);
    if (status == cudaErrorMemoryAllocation) { throw std::runtime_error(message); }
    throw FatalMailboxCudaError(message);
}

// A per-call diagnostic status (P2P attribute query): clear a handled non-fatal error immediately
// so it cannot reach an unrelated CUDA_CHECK(cudaGetLastError()), but never swallow a fatal one.
void handle_diagnostic_cuda_status(cudaError_t status, const char* what) {
    if (status == cudaSuccess) { return; }
    const auto fail = [&](cudaError_t fatal) {
        throw FatalMailboxCudaError(std::string(what) + " failed: " + cuda_status_text(fatal));
    };
    if (fatal_cuda_execution_error(status)) { fail(status); }
    const cudaError_t pending = cudaPeekAtLastError();
    if (fatal_cuda_execution_error(pending)) { fail(pending); }
    (void)cudaGetLastError();
}

} // namespace

const PersistentLayout& ProgramImpl::PeerRuntime::layout(const SequencePlanImpl& plan) {
    // Rank 1 holds drafter state only for the split DFlash2 drafter, and then all of it.
    if (!plan.peer_persistent || plan.peer_persistent->dflash.has_value() !=
                                     plan.peer_persistent->state_images.dflash_local.has_value()) {
        throw std::logic_error("tensor-parallel plan has no rank 1 persistent layout");
    }
    return *plan.peer_persistent;
}

ProgramImpl::PeerRuntime::PeerRuntime(DeviceContext& peer_device, const SequencePlanImpl& plan)
    : device(peer_device),
      elastic_arena(make_elastic_arena(plan, layout(plan), peer_device.device)),
      persistent(layout(plan).bytes, ZeroFill::Yes),
      workspace_storage(plan.workspace.rank_capacity(1, plan.inputs.features.vision_rank),
                        ZeroFill::Yes),
      work(DeviceSpan{workspace_storage.base(), plan.workspace.general_capacity}) {
    const PersistentLayout& own = layout(plan);
    const DeviceSpan backing    = persistent.alloc_bytes(own.bytes, 256);
    decoder      = std::make_unique<qwen3_5::DecoderState>(peer_device.device, backing, own.decoder,
                                                      elastic_arena ? elastic_arena->span()
                                                                         : DeviceSpan{});
    state_images = std::make_unique<qwen3_5::StateImageDevicePool>(backing, own.state_images);
    if (own.replay_records) {
        replay_records.emplace(backing, *own.replay_records);
        replay_fold.emplace(*replay_records, state_images->linear().all_layers_view());
        for (std::int32_t w = 2; w <= replay_records->spec.width; ++w) {
            const auto i = static_cast<std::size_t>(w);
            replay_records_at[i].emplace(replay_records->narrowed(w));
            replay_fold_at[i].emplace(*replay_records_at[i],
                                      state_images->linear().all_layers_view());
        }
    }
    io             = qwen3_5::RoundState(backing, own.round);
    prefill_hidden = own.prefill_hidden.bind(backing);
    if (own.dflash) {
        CyclicKVCache* local = state_images->dflash_local();
        if (local == nullptr) { throw std::logic_error("rank 1 DFlash StateImage has no rings"); }
        dflash.emplace(backing, *own.dflash, *local);
    }
    if (own.score_hidden) { score_hidden = own.score_hidden->bind(backing); }
    if (own.qwen4) {
        if (own.qwen4->expert_table) {
            qwen4_expert_table = own.qwen4->expert_table->bind(backing);
        }
        if (own.qwen4->resident_layers > 0) {
            for (std::size_t plane = 0; plane < qwen4_resident_pool.size(); ++plane) {
                qwen4_resident_pool[plane] =
                    static_cast<std::byte*>(own.qwen4->resident_pool[plane].bind(backing).data);
            }
            qwen4_resident_divisors =
                static_cast<float*>(own.qwen4->resident_divisors->bind(backing).data);
            for (const LayoutRegion& region : own.qwen4->resident_a16) {
                qwen4_resident_a16.push_back(static_cast<std::byte*>(region.bind(backing).data));
            }
        }
        if (own.qwen4->expert_slots > 0) {
            qwen4_cache_pool =
                own.qwen4->bind_pool(elastic_arena ? elastic_arena->span() : backing);
            const auto& q1 = *own.qwen4;
            if (q1.cache_mirror) {
                qwen4_cache_mirror =
                    static_cast<std::int32_t*>(q1.cache_mirror->bind(backing).data);
            }
            qwen4_cache_reads = static_cast<std::int32_t*>(q1.cache_reads->bind(backing).data);
            if (q1.cache_slot_offsets) {
                qwen4_slot_offsets =
                    static_cast<std::int64_t*>(q1.cache_slot_offsets->bind(backing).data);
            }
            if (q1.stage_table) {
                qwen4_stage_table = static_cast<std::int32_t*>(q1.stage_table->bind(backing).data);
                qwen4_stage_picks = static_cast<std::int32_t*>(q1.stage_picks->bind(backing).data);
                for (std::size_t plane = 0; plane < qwen4_staging.size(); ++plane) {
                    qwen4_staging[plane] =
                        static_cast<std::byte*>(q1.stage_pool[plane].bind(backing).data);
                }
            }
            if (own.qwen4->cache_stream_tables) {
                qwen4_stream_tables =
                    static_cast<std::int32_t*>(own.qwen4->cache_stream_tables->bind(backing).data);
            }
            qwen4_cache_table =
                static_cast<std::int32_t*>(own.qwen4->cache_table->bind(backing).data);
            qwen4_cache_divisors =
                static_cast<float*>(own.qwen4->cache_divisors->bind(backing).data);
        }
        if (own.qwen4->decode_ple_rows) {
            qwen4_decode_ple_rows = own.qwen4->decode_ple_rows->bind(backing);
        }
        if (own.qwen4->ple_record) { qwen4_ple_record = own.qwen4->ple_record->bind(backing); }
        if (own.qwen4->draft_extra > 0) {
            for (std::size_t p = 0; p < qwen4_draft_planes.size(); ++p) {
                qwen4_draft_planes[p] =
                    static_cast<std::byte*>(own.qwen4->draft_planes[p].bind(backing).data);
            }
        }
    }
    // A scoring Program decodes nothing: its round state has no decode frame.
    if (static_cast<int>(io.ordinary.has_value()) + static_cast<int>(io.mtp_decode.has_value()) +
            static_cast<int>(io.dflash_decode.has_value()) !=
        (plan.inputs.causal_scoring ? 0 : 1)) {
        throw std::logic_error("tensor-parallel rank 1 needs exactly one of the ordinary, MTP and "
                               "DFlash decode frames");
    }
    if (io.ordinary) { ordinary = execution::ordinary_peer_frame(*io.ordinary); }
}

void ProgramImpl::construct_tensor_parallel(const SequencePlanImpl& plan,
                                            ExecutionContext* execution_in,
                                            const execution::Parameters* peer_parameters_in) {
    if (plan.inputs.tp != 1 && plan.inputs.tp != execution::kTensorParallelWidth) {
        throw std::invalid_argument("Qwen3.5 Program tensor-parallel width must be 1 or 2");
    }
    if ((plan.inputs.tp == execution::kTensorParallelWidth) !=
            (execution_in != nullptr && peer_parameters_in != nullptr) ||
        (execution_in != nullptr && execution_in->tp != plan.inputs.tp)) {
        throw std::invalid_argument(
            "Qwen3.5 Program execution context does not match the sequence plan width");
    }
    if (execution_in != nullptr) {
        if (!execution_in->dev[0] || !execution_in->dev[1] || &*execution_in->dev[0] != &device ||
            &peer_parameters_in->model != &parameters.model || peer_parameters_in->device != 1 ||
            parameters.device != 0 || parameters.model.device_count() != plan.inputs.tp) {
            throw std::invalid_argument(
                "tensor-parallel Program requires rank 0 and rank 1 Parameters of one two-device "
                "Model on its ExecutionContext");
        }
        if (vision_enabled && (!workspace_plan.vision_receiver ||
                               !(vision_rank == 0 ? parameters : *peer_parameters_in).vision ||
                               (vision_rank == 0 ? *peer_parameters_in : parameters).vision)) {
            throw std::invalid_argument(
                "tensor-parallel Vision requires the tower on exactly its vision rank");
        }
        execution_context = execution_in;
        peer_parameters   = peer_parameters_in;
        if ((speculative_backend == SpeculativeBackend::Mtp ||
             speculative_backend == SpeculativeBackend::DFlash2) &&
            proposal_head == ProposalHead::Optimized) {
            tp_transport_status.proposal_head =
                peer_parameters->proposal ? "split by vocabulary" : "rank 0";
        }
        if (speculative_backend == SpeculativeBackend::DFlash2) {
            tp_transport_status.drafter =
                !execution::dflash2_drafter_split(*peer_parameters) ? "rank 0"
                : execution::dflash2_selector_rank(parameters) == 1
                    ? "split (16/4 attention heads, MLP halves per rank; selector on rank 1)"
                    : "split (16/4 attention heads, MLP halves per rank; selector on rank 0)";
        }
        {
            // cudaMalloc is neither stream-ordered nor capturable: rank 1's storage is allocated
            // once, here, with rank 1 current.
            const ScopedCurrentDevice rank1(execution_context->dev[1]->device);
            peer = std::make_unique<PeerRuntime>(*execution_context->dev[1], plan);
            peer_events.emplace(*execution_context);
            gdn_gating_overlap.emplace(*execution_context);
            // Eager exchanges (prefill chunks) through pinned host buffers, asynchronously,
            // instead of the driver-staged peer copy that blocks the host per call. That copy is
            // only staged without P2P: with peer access it is a direct device-to-device copy and
            // faster than two host hops (more than twice the prefill throughput on a P2P board).
            // So with P2P the direct copy stays, except with elastic KV, whose
            // lent workspace is VMM memory the peer pull cannot read (startup.cpp keeps
            // the lending on that assumption). NINFER_TP_HOST_EXCHANGE=1 forces it on.
            // The Engine publishes the effective peer-access fact on ExecutionContext.
            // With peer access and no HostExchange, the 27B prefill overlap's split-phase sums take
            // ops::PeerLanes (the direct copy on a side stream per rank);
            // NINFER_TP_PEER_OVERLAP=force attaches the lanes without P2P too (correctness test).
            // The decision table is eager_transport.h (unit-tested on the host).
            const char* host_exchange_env = std::getenv("NINFER_TP_HOST_EXCHANGE");
            const char* peer_overlap_env  = std::getenv("NINFER_TP_PEER_OVERLAP");
            if (!execution_context->peer_access.has_value()) {
                execution_context->peer_access = ops::enable_peer_access(*execution_context);
            }
            const bool peer_access = *execution_context->peer_access;
            const Tp2EagerTransport eager =
                tp2_eager_transport(peer_access, plan.inputs.elastic_kv.enabled,
                                    host_exchange_env ? host_exchange_env : "",
                                    peer_overlap_env ? peer_overlap_env : "");
            const ops::HostExchange::Payload payload = plan.inputs.tp_ar_payload_int8
                                                           ? ops::HostExchange::Payload::INT8
                                                           : ops::HostExchange::Payload::FP16;
            if (eager.host_exchange) {
                // All of its page-locked memory now, for the widest prompt chunk, round and
                // logits the plan runs: serving allocates none, and a budget too small for it
                // stops the startup here instead of a prompt later.
                const std::uint32_t prompt = std::min(plan.prefill_chunk, plan.inputs.capacity);
                const std::uint32_t round  = max_concurrency * (draft_window + 1U);
                const std::uint32_t logits =
                    std::max(round, causal_scoring ? kCausalScoreTile : 1U);
                const TextConfig& text   = parameters.model.config().text;
                const std::int32_t rows1 = peer_parameters->text.output_head.weight.n;
                try {
                    host_exchange.emplace(
                        *execution_context,
                        execution::host_exchange_capacity(text, prompt, round, logits, rows1),
                        ops::HostExchange::kChunkBytes, /*read_by_kernel=*/false,
                        ops::HostExchange::Route::Pinned, payload);
                } catch (const std::runtime_error& error) {
                    // Name what sizes the buffers most, and a flag only where one lowers it.
                    std::string cause;
                    switch (execution::host_exchange_bound(text, prompt, round, logits, rows1)) {
                    case execution::HostExchangeBound::PromptChunk:
                        cause = plan.qwen4_base_chunk > 0
                                    ? "the routed experts' prompt chunk of " +
                                          std::to_string(prompt) + " columns, which no flag sets"
                                    : "--prefill-chunk (" + std::to_string(prompt) +
                                          " here); a smaller one lowers it";
                        break;
                    case execution::HostExchangeBound::Logits:
                        if (causal_scoring) {
                            cause = "the scoring tile of " + std::to_string(logits) +
                                    " logit columns, which no flag sets";
                            break;
                        }
                        [[fallthrough]];
                    case execution::HostExchangeBound::Round:
                        cause = "--max-concurrency x (--draft-tokens + 1) (" +
                                std::to_string(round) + " columns here); fewer lower it";
                        break;
                    }
                    throw std::runtime_error(std::string(error.what()) + ". Mostly sized by " +
                                             cause);
                }
            } else if (parameters.model.config().text.qwen4()) {
                // Non-pinned Qwen4 (effective peer access, non-elastic device-arena backing and
                // no forced host route): packed prefill moves its column groups directly into
                // the peer's staging half, with no pinned payload buffers (Capacity{}).
                host_exchange.emplace(*execution_context, ops::HostExchange::Capacity{},
                                      ops::HostExchange::kChunkBytes,
                                      /*read_by_kernel=*/false,
                                      ops::HostExchange::Route::DirectColumns, payload);
            }
            if (host_exchange) { peer_events->attach_host_exchange(&*host_exchange); }
            if (eager.peer_lanes) {
                peer_lanes.emplace(*execution_context, eager.peer_lanes_direct);
                peer_events->attach_peer_lanes(&*peer_lanes);
            }
            tp_transport_status.eager_transport =
                eager.host_exchange ? "pinned host exchange" : "direct peer copies";
            if (parameters.model.config().text.qwen4()) {
                tp_transport_status.eager_transport += plan.inputs.tp_ar_payload_int8
                                                           ? " | prefill payload: int8"
                                                           : " | prefill payload: fp16";
            }
            // The plain residual (dense Qwen3.5) overlaps each prefill chunk's exchanges
            // (TextForward::run_plain); the hyper-connection residual exchanges by column
            // groups and slices of its own (moe_combine, output_projection).
            // Chunks the halves do not take run sliced on the same lanes.
            if (!parameters.model.config().text.hyper_connection) {
                tp_transport_status.prefill_overlap =
                    eager.peer_lanes ? (eager.peer_lanes_direct
                                            ? "direct peer lanes + slices"
                                            : "driver-staged peer lanes (test only) + slices")
                                     : "pinned host lanes + slices";
            }
            if (use_cuda_graph) {
                graph_bridge.emplace(execution_context->dev[0]->device,
                                     execution_context->dev[1]->device);
                const auto& text = parameters.model.config().text;
                const auto* moe  = std::get_if<MoeConfig>(&text.ffn);
                // The measured Qwen4-35B-A3B configuration: the shape whose device-mailbox
                // benefit was qualified. Any other shape falls back to copies.
                const bool qualified = text.qwen4_routed_experts() && text.hidden_size == 2048 &&
                                       text.num_hidden_layers == 40 && moe != nullptr &&
                                       moe->num_experts == 256 && moe->num_experts_per_tok == 8 &&
                                       moe->moe_intermediate_size == 512 &&
                                       moe->shared_expert_intermediate_size == 512;
                const bool requested =
                    execution_context->tp_mailbox_requested.value_or(plan.inputs.tp_mailbox);
                const auto transport = captured_transport(requested, peer_access, qualified);
                if (transport != CapturedTransport::Copies) {
                    // One slot carries one request's widest exchange, the [hidden, K+1]
                    // verification activation; the wide slots a full batch's.
                    // Qwen4Exp exchanges its MoE partials in FP32 (allreduce_sum_f32, one
                    // rounding after the sum): its slot carries [hidden, K+1] FP32.
                    const std::size_t element =
                        text.qwen4() ? sizeof(float) : sizeof(std::uint16_t);
                    const std::size_t slot_bytes = static_cast<std::size_t>(text.hidden_size) *
                                                   (static_cast<std::size_t>(draft_window) + 1U) *
                                                   element;
                    const std::size_t wide_slot_bytes =
                        tp2_mailbox_wide_slot_bytes(slot_bytes, max_concurrency);
                    // Rank 1's half of a round's logits, streamed to rank 0.
                    const std::size_t gather_bytes =
                        static_cast<std::size_t>(peer_parameters->text.output_head.weight.n) *
                        max_concurrency * (static_cast<std::size_t>(draft_window) + 1U) *
                        sizeof(std::uint16_t);
                    start_peer_mailbox(slot_bytes, wide_slot_bytes,
                                       transport == CapturedTransport::Device
                                           ? ops::MailboxStorage::Device
                                           : ops::MailboxStorage::Host,
                                       true, false, gather_bytes);
                } else {
                    tp_transport_status.transport = "copies";
                }
            } else {
                tp_transport_status.transport = "copies";
            }
        }
    }
    // The startup transport is final (tp 1: empty): publish it for external readers.
    publish_tp_transport();
}

void ProgramImpl::bind_tensor_parallel_execution() {
    set_peer_i32(peer->io.text_kv_table_row, 0);
    if (!causal_scoring) { set_peer_i32(peer->io.backend_kv_table_row, 0); }
    const bool mtp         = speculative_backend == SpeculativeBackend::Mtp;
    const bool speculative = speculative_backend != SpeculativeBackend::None;
    if (mtp && (!peer->io.mtp || !peer->io.mtp_decode || !peer->replay_records ||
                peer->decoder->mtp_cache() == nullptr)) {
        throw std::logic_error("tensor-parallel rank 1 has no MTP storage");
    }
    // Rank 1 verifies DFlash2 proposals in its own copy of the decode frame and records its
    // GDN heads for the commit fold. With the split drafter it also holds its half of the drafter
    // and all of the drafter's state (rings of its four KV heads, prefill and pending features).
    const bool split_drafter = speculative_backend == SpeculativeBackend::DFlash2 &&
                               execution::dflash2_drafter_split(*peer_parameters);
    if (speculative_backend == SpeculativeBackend::DFlash2 &&
        (!peer->io.dflash_decode || !peer->replay_records ||
         peer->dflash.has_value() != split_drafter ||
         (peer->state_images->dflash_local() != nullptr) != split_drafter ||
         execution::dflash2_drafter_split(parameters) != split_drafter)) {
        throw std::logic_error("tensor-parallel rank 1 has no DFlash2 verification storage");
    }
    if (split_drafter) {
        if (!peer->io.dflash_prefill) {
            throw std::logic_error("tensor-parallel rank 1 has no DFlash2 prefill controls");
        }
        peer->drafter.emplace(execution::DFlashPeerDrafter{
            .execution = {peer->device, *peer_parameters, peer->work, peer->state_images->linear(),
                          &*peer->replay_records, peer->io, peer->prefill_hidden, prefill_chunk,
                          proposal_head},
            .dflash    = *peer->dflash,
        });
    }
    tp_execution.emplace(execution::TpExecution{
        .execution            = execution_context,
        .events               = &*peer_events,
        .parameters           = peer_parameters,
        .work                 = &peer->work,
        .linear_attention     = &peer->state_images->linear(),
        .text_cache           = &peer->decoder->text_kv,
        .text_kv_table_row    = peer->io.text_kv_table_row,
        .rope_delta           = peer->io.rope_delta,
        .ordinary             = peer->io.ordinary ? &peer->ordinary : nullptr,
        .replay_records       = speculative ? &*peer->replay_records : nullptr,
        .mtp_cache            = mtp ? peer->decoder->mtp_cache() : nullptr,
        .mtp_kv               = {},
        .backend_kv_table_row = mtp ? peer->io.backend_kv_table_row : Tensor{},
        .mtp                  = mtp ? &*peer->io.mtp : nullptr,
        .prefill_hidden       = mtp ? peer->prefill_hidden : Tensor{},
    });
    tp_execution->gdn_gating = gdn_gating_overlap ? &*gdn_gating_overlap : nullptr;
    if (peer->drafter) { tp_execution->dflash = &*peer->drafter; }
}

void ProgramImpl::attach_tensor_parallel_mirrors() {
    // Rank 0's pools own all page, row and slot bookkeeping; every physical mutation they issue
    // (page zero/copy, execution-row acquire/release/publication, StateImage zero/copy) is
    // replayed at the same indices on rank 1's pool, on rank 1's stream. Attached before any
    // mutation, so both ranks start from the same, empty addressing. Host transfers move rank 1's
    // half on rank 1's transfer stream; the context transfer events order and await it.
    const DeviceContext& rank1 = peer->device;
    {
        const ScopedCurrentDevice scope(rank1.device);
        peer_transfer_order_.emplace(rank1);
    }
    const DeviceKVMirror where{.device          = rank1.device,
                               .stream          = rank1.stream,
                               .transfer_stream = rank1.transfer_stream,
                               .transfer_order  = &*peer_transfer_order_};
    decoder->text_kv.page_pool().attach_mirror(peer->decoder->text_kv.page_pool(), where);
    decoder->text_kv.execution_tables().attach_mirror(peer->decoder->text_kv.execution_tables(),
                                                      where);
    if (qwen3_5::PagedKVCache* mtp = decoder->mtp_cache()) {
        // The MTP rows are leased with the sequence's backend address space; the mirror takes and
        // releases rank 1's lease on the same row with rank 0's.
        qwen3_5::PagedKVCache* peer_mtp = peer->decoder->mtp_cache();
        if (peer_mtp == nullptr) { throw std::logic_error("tensor-parallel rank 1 has no MTP KV"); }
        mtp->page_pool().attach_mirror(peer_mtp->page_pool(), where);
        mtp->execution_tables().attach_mirror(peer_mtp->execution_tables(), where);
    }
    state_images->attach_mirror(*peer->state_images, rank1.device, rank1.stream,
                                rank1.transfer_stream, &*peer_transfer_order_);
}

std::optional<execution::TpExecution>
ProgramImpl::prefill_tp_binding(const SequenceState& sequence) const {
    if (!tp_execution) { return std::nullopt; }
    execution::TpExecution binding = *tp_execution;
    if (speculative_backend == SpeculativeBackend::Mtp) {
        if (decoder->mtp_cache() == nullptr || !sequence.kv || !sequence.kv->backend ||
            !backend_kv_addresses->active(*sequence.kv->backend)) {
            throw std::logic_error("sequence has no active MTP KV execution mapping");
        }
        const KVExecutionRowLease& row = decoder->mtp_cache()->execution_tables().mirror_row(
            backend_kv_addresses->execution_row(*sequence.kv->backend).handle());
        binding.mtp_kv = peer->decoder->mtp_cache()->execution_view(row);
    }
    return binding;
}

void ProgramImpl::start_peer_mailbox(std::size_t slot_bytes, std::size_t wide_slot_bytes,
                                     ops::MailboxStorage storage, bool probe,
                                     bool allow_setup_fallback, std::size_t gather_bytes) {
    const auto storage_name = [](ops::MailboxStorage value) {
        return value == ops::MailboxStorage::Device ? "device" : "host";
    };
    const auto append_reason = [&](const std::string& reason) {
        tp_transport_status.fallback +=
            (tp_transport_status.fallback.empty() ? "" : "; then ") + reason;
    };
    // Checks both ranks are idle before a recoverable setup failure continues on the fallback
    // chain. A failed synchronization (or a fatal CUDA error) stops startup/recovery with both
    // the original setup cause and the synchronization status in the message.
    const auto continue_after_setup_failure = [&](const std::string& cause) {
        const cudaError_t pending = cudaPeekAtLastError();
        if (fatal_cuda_execution_error(pending)) {
            throw std::runtime_error(cause + "; CUDA runtime reports " + cuda_status_text(pending));
        }
        // Clear the handled non-fatal setup status before checking the devices.
        (void)cudaGetLastError();
        for (const auto& context : execution_context->dev) {
            const ScopedCurrentDevice scope(context->device);
            const cudaError_t sync_status = cudaDeviceSynchronize();
            if (sync_status != cudaSuccess) {
                throw std::runtime_error(cause + "; cudaDeviceSynchronize failed on device " +
                                         std::to_string(context->device) + ": " +
                                         cuda_status_text(sync_status));
            }
        }
        peer_events->attach_mailbox(nullptr);
        peer_mailbox.reset();
        tp_transport_status.transport  = "copies";
        tp_transport_status.slot_bytes = 0;
        tp_transport_status.storage.clear();
        append_reason(cause);
    };

    // One candidate storage. Device setup/probe failures that are recoverable and probe
    // rejections follow the fallback chain; a Host-first setup failure propagates unless
    // allow_setup_fallback is set, while a Host replacement after a Device failure can use copies
    // except for a failed synchronization or fatal CUDA error, which always stop startup/recovery.
    // Invalid configuration and logic errors propagate on every route.
    // probe_peer_mailbox() detaches and destroys a rejected mailbox and records its reason before
    // returning false.
    const auto try_start = [&](ops::MailboxStorage candidate, bool throw_on_host_setup_error) {
        const bool gpu = candidate == ops::MailboxStorage::Device;
        tp_transport_status.storage.clear();
        try {
            const auto budget = tp2_exchange_prefetch_bytes();
            peer_mailbox.emplace(*execution_context, slot_bytes, 2, wide_slot_bytes, candidate);
            // Qwen4Exp: the exchanges release the next hyper-connection mixer early
            // (its Down launch streams its weights under the exchange).
            peer_mailbox->set_release_dependents(parameters.model.config().text.qwen4());
            // Decode exchanges prefetch the leading rows of the next GEMM's weights into L2 while
            // they wait on PCIe (PeerMailbox::set_l2_prefetch; the dense text forward names them).
            // NINFER_TP_EXCHANGE_PREFETCH_KIB sets the bytes per exchange, 0 turns it off; timings
            // only, never a result bit.
            peer_mailbox->set_l2_prefetch_budget(budget);
            if (gather_bytes != 0) { peer_mailbox->reserve_gather(gather_bytes); }
            peer_events->attach_mailbox(&*peer_mailbox);
            tp_transport_status.slot_bytes = peer_mailbox->max_bytes();
            if (probe) {
                if (!probe_peer_mailbox()) { return false; }
            } else {
                tp_transport_status.transport = "mailbox";
            }
            tp_transport_status.storage = gpu ? "device" : "host";
            return true;
        } catch (const FatalMailboxCudaError&) { throw; } catch (const std::runtime_error& error) {
            if (!gpu && throw_on_host_setup_error) { throw; }
            // Graph and scratch RAII unwind first.
            continue_after_setup_failure(std::string(storage_name(candidate)) +
                                         " mailbox setup failed: " + error.what());
            return false;
        }
    };

    if (try_start(storage, !allow_setup_fallback)) { return; }
    if (storage == ops::MailboxStorage::Device) {
        // A failed Device setup or rejected Device probe does not imply the Host mailbox will
        // fail: try an ordinary Host mailbox with the same sizes and gather slab and the normal
        // startup Host probe policy (NINFER_TP_MAILBOX_PROBE=off skips it, =fail fails it). A
        // failed replacement continues on copies with both causes recorded.
        (void)try_start(ops::MailboxStorage::Host, false);
    }
}

bool ProgramImpl::probe_peer_mailbox() {
    const char* setting_env        = std::getenv("NINFER_TP_MAILBOX_PROBE");
    const std::string_view setting = setting_env != nullptr ? setting_env : "";
    const bool gpu                 = peer_mailbox->storage() == ops::MailboxStorage::Device;
    const bool force_failure       = setting == "fail" || (setting == "fail-device" && gpu);
    // The pair's native-atomic support, both directions. The device mailbox's cross-device flag
    // ordering relies on the PTX .sys release/acquire guarantee, which holds even where this is 0
    // (peer_exchange.cuh); record it so the qualification output names the reliance. Either
    // direction's failed query leaves the value unknown (-1), and its handled error is cleared
    // at once so it cannot escape to an unrelated launch.
    tp_transport_status.native_atomic_supported = -1;
    {
        int forward                      = -1;
        int reverse                      = -1;
        const int device0                = execution_context->dev[0]->device;
        const int device1                = execution_context->dev[1]->device;
        const cudaError_t forward_status = cudaDeviceGetP2PAttribute(
            &forward, cudaDevP2PAttrNativeAtomicSupported, device0, device1);
        handle_diagnostic_cuda_status(forward_status, "cudaDeviceGetP2PAttribute(forward)");
        const cudaError_t reverse_status = cudaDeviceGetP2PAttribute(
            &reverse, cudaDevP2PAttrNativeAtomicSupported, device1, device0);
        handle_diagnostic_cuda_status(reverse_status, "cudaDeviceGetP2PAttribute(reverse)");
        if (forward_status == cudaSuccess && reverse_status == cudaSuccess && forward >= 0 &&
            reverse >= 0) {
            tp_transport_status.native_atomic_supported = (forward == 1 && reverse == 1) ? 1 : 0;
        }
    }
    if (setting == "off" && !gpu) {
        tp_transport_status.probe_ms  = 0.0;
        tp_transport_status.transport = "mailbox";
        return true;
    }
    // A slow-but-alive mailbox is worse than the copies: every decode step crosses it about
    // twice per layer, so a round trip past this bound would cost more than the staged path.
    constexpr double kMaxRoundTripMs = 50.0;
    constexpr std::size_t kBytes     = 4096; // whole 16-byte vectors, inside every slot
    constexpr std::int32_t kElements = static_cast<std::int32_t>(kBytes / sizeof(std::uint16_t));
    // Several replays of the one captured graph advance every lane's epoch and reuse both slots
    // with no host reset of the mailbox (only the in-place operands are re-uploaded). A memset
    // queued on rank 1 before its exchanges skews the ranks so rank 0's poller must wait for a
    // late peer. A wide-slot exchange joins them when the mailbox carries wide slots.
    constexpr int kReplays           = 4;
    constexpr std::size_t kSkewBytes = 4u << 20;
    DeviceContext& rank0             = *execution_context->dev[0];
    DeviceContext& rank1             = *execution_context->dev[1];
    const std::size_t wide_bytes =
        peer_mailbox->wide_slot_bytes() > peer_mailbox->slot_bytes()
            ? peer_mailbox->wide_slot_bytes() & ~static_cast<std::size_t>(15)
            : 0;
    const bool has_wide = wide_bytes > peer_mailbox->slot_bytes();

    struct Scratch {
        int device    = 0;
        void* buffer  = nullptr;
        void* staging = nullptr;

        explicit Scratch(int device_in) : device(device_in) {
            const ScopedCurrentDevice current(device);
            check_probe_allocation(cudaMalloc(&buffer, 5 * kBytes),
                                   "mailbox probe scratch cudaMalloc");
            staging = static_cast<char*>(buffer) + 2 * kBytes;
            CUDA_CHECK(cudaMemset(buffer, 0, 5 * kBytes));
        }

        void* fp32() const { return static_cast<char*>(buffer) + kBytes; }

        void* fp32_staging() const { return static_cast<char*>(staging) + kBytes; }

        void* bf16_out() const { return static_cast<char*>(buffer) + 4 * kBytes; }

        ~Scratch() {
            const ScopedCurrentDevice current(device);
            cudaFree(buffer);
        }

        Scratch(const Scratch&)            = delete;
        Scratch& operator=(const Scratch&) = delete;
    };

    // The wide-slot operand and staging in one allocation per rank (only with wide slots).
    struct WideScratch {
        int device        = 0;
        void* buffer      = nullptr;
        std::size_t bytes = 0;

        WideScratch(int device_in, std::size_t bytes_in) : device(device_in), bytes(bytes_in) {
            const ScopedCurrentDevice current(device);
            check_probe_allocation(cudaMalloc(&buffer, 2 * bytes),
                                   "mailbox probe wide scratch cudaMalloc");
            CUDA_CHECK(cudaMemset(buffer, 0, 2 * bytes));
        }

        void* operand() const { return buffer; }

        void* staging() const { return static_cast<char*>(buffer) + bytes; }

        ~WideScratch() {
            const ScopedCurrentDevice current(device);
            cudaFree(buffer);
        }

        WideScratch(const WideScratch&)            = delete;
        WideScratch& operator=(const WideScratch&) = delete;
    };

    // Rank 1's skew buffer: a memset of it before the exchanges delays rank 1's publish.
    struct Skew {
        int device = 0;
        void* data = nullptr;

        Skew(int device_in, std::size_t bytes) : device(device_in) {
            const ScopedCurrentDevice current(device);
            check_probe_allocation(cudaMalloc(&data, bytes), "mailbox probe skew cudaMalloc");
        }

        ~Skew() {
            const ScopedCurrentDevice current(device);
            cudaFree(data);
        }

        Skew(const Skew&)            = delete;
        Skew& operator=(const Skew&) = delete;
    };

    bool hang         = false;
    bool selected     = true;
    bool correct      = true;
    double elapsed_ms = 0.0;
    {
        const Scratch scratch0(rank0.device);
        const Scratch scratch1(rank1.device);
        std::optional<WideScratch> wide0;
        std::optional<WideScratch> wide1;
        if (has_wide) {
            wide0.emplace(rank0.device, wide_bytes);
            wide1.emplace(rank1.device, wide_bytes);
        }
        const Skew skew(rank1.device, kSkewBytes);
        using Words = std::array<std::uint32_t, 2 * kBytes / sizeof(std::uint32_t)>;
        // Exact 1 + 2 in each BF16 half and in each FP32 word, per rank.
        Words words0{};
        Words words1{};
        std::fill_n(words0.begin(), words0.size() / 2, 0x3f803f80U);
        std::fill_n(words0.begin() + words0.size() / 2, words0.size() / 2, 0x3f800000U);
        std::fill_n(words1.begin(), words1.size() / 2, 0x40004000U);
        std::fill_n(words1.begin() + words1.size() / 2, words1.size() / 2, 0x40000000U);
        std::vector<std::uint32_t> wide_words0;
        std::vector<std::uint32_t> wide_words1;
        if (has_wide) {
            wide_words0.assign(wide_bytes / sizeof(std::uint32_t), 0x3f803f80U);
            wide_words1.assign(wide_bytes / sizeof(std::uint32_t), 0x40004000U);
        }
        // The exchange sums in place, so re-upload the operands before every replay; the
        // mailbox's epochs and flags are never reset (that is what the replays exercise).
        const auto upload_operands = [&] {
            {
                const ScopedCurrentDevice current(rank0.device);
                CUDA_CHECK(cudaMemcpy(scratch0.buffer, words0.data(), sizeof(Words),
                                      cudaMemcpyHostToDevice));
                if (has_wide) {
                    CUDA_CHECK(cudaMemcpy(wide0->operand(), wide_words0.data(), wide_bytes,
                                          cudaMemcpyHostToDevice));
                }
            }
            {
                const ScopedCurrentDevice current(rank1.device);
                CUDA_CHECK(cudaMemcpy(scratch1.buffer, words1.data(), sizeof(Words),
                                      cudaMemcpyHostToDevice));
                if (has_wide) {
                    CUDA_CHECK(cudaMemcpy(wide1->operand(), wide_words1.data(), wide_bytes,
                                          cudaMemcpyHostToDevice));
                }
            }
        };
        const std::array<Tensor, 2> partial{
            Tensor(scratch0.fp32(), DType::FP32, {1, kElements / 2}),
            Tensor(scratch1.fp32(), DType::FP32, {1, kElements / 2})};
        const std::array<Tensor, 2> fp32_staging{
            Tensor(scratch0.fp32_staging(), DType::FP32, {1, kElements / 2}),
            Tensor(scratch1.fp32_staging(), DType::FP32, {1, kElements / 2})};
        const std::array<Tensor, 2> bf16_out{
            Tensor(scratch0.bf16_out(), DType::BF16, {1, kElements / 2}),
            Tensor(scratch1.bf16_out(), DType::BF16, {1, kElements / 2})};
        const std::array<Tensor, 2> buffer{Tensor(scratch0.buffer, DType::BF16, {1, kElements}),
                                           Tensor(scratch1.buffer, DType::BF16, {1, kElements})};
        const std::array<Tensor, 2> staging{Tensor(scratch0.staging, DType::BF16, {1, kElements}),
                                            Tensor(scratch1.staging, DType::BF16, {1, kElements})};
        std::array<Tensor, 2> wide_buffer{};
        std::array<Tensor, 2> wide_staging{};
        if (has_wide) {
            const std::int32_t wide_elements =
                static_cast<std::int32_t>(wide_bytes / sizeof(std::uint16_t));
            wide_buffer  = {Tensor(wide0->operand(), DType::BF16, {1, wide_elements}),
                            Tensor(wide1->operand(), DType::BF16, {1, wide_elements})};
            wide_staging = {Tensor(wide0->staging(), DType::BF16, {1, wide_elements}),
                            Tensor(wide1->staging(), DType::BF16, {1, wide_elements})};
        }
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        {
            const ScopedCurrentDevice current(rank0.device);
            CUDA_CHECK(cudaDeviceSynchronize());
            {
                const ScopedCurrentDevice peer_sync(rank1.device);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            const std::uint64_t exchanges = peer_mailbox->captured_exchanges();
            definition.capture(
                rank0.stream,
                [&] {
                    if (force_failure) {
                        // Only rank 0 enqueues its half: the poller must give up and report.
                        peer_mailbox->enqueue_exchange_sum(0, peer_mailbox->take_capture_slot(),
                                                           scratch0.buffer, kBytes, rank0.stream);
                    } else {
                        // Skew: rank 1 memsets before its exchanges, so rank 0 arrives first and
                        // its poller must wait for the late peer's release.
                        CUDA_CHECK(cudaSetDevice(rank1.device));
                        CUDA_CHECK(cudaMemsetAsync(skew.data, 0, kSkewBytes, rank1.stream));
                        ops::allreduce_sum(buffer, staging, *execution_context, *peer_events);
                        ops::allreduce_sum_f32(partial, fp32_staging, &bf16_out, *execution_context,
                                               *peer_events);
                        if (has_wide) {
                            ops::allreduce_sum(wide_buffer, wide_staging, *execution_context,
                                               *peer_events);
                        }
                    }
                    CUDA_CHECK(cudaSetDevice(rank0.device));
                },
                DecodeGraphPeerCapture{.bridge = &*graph_bridge, .stream = rank1.stream});
            // The all-reduces took the mailbox when they took a slot; the staged path takes none.
            const std::uint64_t expected = force_failure ? 1 : 2 + (has_wide ? 1 : 0);
            selected = peer_mailbox->captured_exchanges() == exchanges + expected;
            executable.instantiate(definition);
            // Exact 3 (1 + 2) in every BF16 word, FP32 word and rounded BF16 output, per replay.
            const auto verify = [&] {
                bool ok = true;
                Words read{};
                for (const Scratch* scratch : {&scratch0, &scratch1}) {
                    const ScopedCurrentDevice current(scratch->device);
                    CUDA_CHECK(cudaMemcpy(read.data(), scratch->buffer, sizeof(Words),
                                          cudaMemcpyDeviceToHost));
                    for (std::size_t i = 0; i < read.size(); ++i) {
                        ok &= read[i] == (i < read.size() / 2 ? 0x40404040U : 0x40400000U);
                    }
                    using OutWords = std::array<std::uint32_t, kBytes / 2 / sizeof(std::uint32_t)>;
                    OutWords out_words{};
                    CUDA_CHECK(cudaMemcpy(out_words.data(), scratch->bf16_out(), sizeof(out_words),
                                          cudaMemcpyDeviceToHost));
                    for (std::uint32_t word : out_words) { ok &= word == 0x40404040U; }
                }
                if (has_wide) {
                    std::vector<std::uint32_t> wide_read(wide_bytes / sizeof(std::uint32_t));
                    for (const WideScratch* wide : {&*wide0, &*wide1}) {
                        const ScopedCurrentDevice current(wide->device);
                        CUDA_CHECK(cudaMemcpy(wide_read.data(), wide->operand(), wide_bytes,
                                              cudaMemcpyDeviceToHost));
                        for (std::uint32_t word : wide_read) { ok &= word == 0x40404040U; }
                    }
                }
                return ok;
            };
            for (int replay = 0; replay < kReplays; ++replay) {
                upload_operands();
                const auto start = std::chrono::steady_clock::now();
                executable.launch(rank0.stream);
                CUDA_CHECK(cudaStreamSynchronize(rank0.stream));
                {
                    const ScopedCurrentDevice peer_sync(rank1.device);
                    CUDA_CHECK(cudaStreamSynchronize(rank1.stream));
                }
                elapsed_ms = std::max(elapsed_ms, std::chrono::duration<double, std::milli>(
                                                      std::chrono::steady_clock::now() - start)
                                                      .count());
                correct &= verify();
                if (peer_mailbox->hang_reported()) { break; }
            }
        }
        hang = peer_mailbox->hang_reported();
    }
    tp_transport_status.probe_ms = elapsed_ms;
    if (!hang && selected && correct && elapsed_ms <= kMaxRoundTripMs) {
        tp_transport_status.transport = "mailbox";
        return true;
    }
    const std::string mailbox = gpu ? "device" : "host";
    std::string reason;
    if (hang) {
        reason = "the " + mailbox + " mailbox startup probe exchange timed out";
    } else if (!selected) {
        reason = "the " + mailbox + " mailbox startup probe did not capture a mailbox exchange";
    } else if (!correct) {
        reason = "the " + mailbox + " mailbox startup probe returned an incorrect BF16 or FP32 sum";
    } else {
        reason = "the " + mailbox + " mailbox startup probe exchange took " +
                 std::to_string(static_cast<long>(elapsed_ms)) + " ms";
    }
    tp_transport_status.fallback +=
        (tp_transport_status.fallback.empty() ? "" : "; then ") + reason;
    tp_transport_status.transport  = "copies";
    tp_transport_status.slot_bytes = 0;
    tp_transport_status.storage.clear();
    peer_events->attach_mailbox(nullptr);
    peer_mailbox.reset();
    return false;
}

void ProgramImpl::synchronize_devices() const {
    if (peer) { peer->device.synchronize(); }
    device.synchronize();
    if (peer_mailbox && peer_mailbox->hang_reported()) {
        std::string transport = tp_transport_status.transport;
        if (tp_transport_status.probe_ms > 0.0) {
            transport += ", startup probe " +
                         std::to_string(static_cast<long>(tp_transport_status.probe_ms * 1000.0)) +
                         " us";
        }
        throw std::runtime_error("tensor-parallel mailbox exchange timed out waiting for the peer "
                                 "device (captured all-reduces: " +
                                 transport + "); the two ranks' results diverged");
    }
}

void ProgramImpl::publish_tp_transport() {
    tp_transport_published.store(std::make_shared<const TpTransportStatus>(tp_transport_status),
                                 std::memory_order_release);
}

bool ProgramImpl::degrade_peer_mailbox(std::string_view when) {
    if (!peer_mailbox || !tp_execution) { return false; }
    // The executables bake in the hung mailbox's slab and words: they go first.
    ordinary_graphs = {};
    mtp_graphs      = {};
    for (DecodeGraphFamily& family : mtp_wide_graphs) { family = {}; }
    for (DecodeGraphFamily& family : mtp_low_graphs) { family = {}; }
    for (DecodeGraphFamily& family : dflash_wide_graphs) { family = {}; }
    dflash_graphs                     = {};
    const std::size_t slot_bytes      = peer_mailbox->slot_bytes();
    const std::size_t wide_slot_bytes = peer_mailbox->wide_slot_bytes();
    const std::size_t gather_bytes    = peer_mailbox->gather_bytes();
    const auto storage                = peer_mailbox->storage();
    peer_events->attach_mailbox(nullptr);
    peer_mailbox.reset();
    const std::string previous = tp_transport_status.transport;
    const std::string reason =
        std::string(storage == ops::MailboxStorage::Device ? "device" : "host") +
        " mailbox exchange timed out " + std::string(when) + " (" + previous + ")";
    tp_transport_status.fallback +=
        (tp_transport_status.fallback.empty() ? "" : "; then ") + reason;
    const bool speculative = speculative_backend == SpeculativeBackend::Mtp ||
                             speculative_backend == SpeculativeBackend::DFlash2;
    const bool draft_on_copies = tp_execution->staged_draft_collectives;
    if (storage == ops::MailboxStorage::Device && !speculative && !draft_on_copies) {
        // An ordinary hung Device mailbox steps down to a fresh full Host mailbox, retaining
        // its gather slab; the next hang goes to the copies. A recoverable recovery setup error
        // continues on copies with both causes recorded; a failed synchronization or fatal CUDA
        // error fails recovery.
        start_peer_mailbox(slot_bytes, wide_slot_bytes, ops::MailboxStorage::Host, false, true,
                           gather_bytes);
        if (peer_mailbox) {
            publish_tp_transport();
            return true;
        }
    } else if (speculative && !draft_on_copies) {
        // Recreate a fresh Host mailbox without re-probing it or reserving gather lanes: the
        // hung mailbox's words have diverged, and no exchange may follow the first transfer one
        // rank has to wait for. A recoverable setup error during recovery continues on the copies
        // instead of failing the Engine; a failed synchronization or fatal CUDA error fails
        // recovery.
        tp_execution->staged_draft_collectives = true;
        start_peer_mailbox(slot_bytes, wide_slot_bytes, ops::MailboxStorage::Host, false, true, 0);
        if (peer_mailbox) {
            tp_transport_status.transport += speculative_backend == SpeculativeBackend::Mtp
                                                 ? ", MTP draft on copies"
                                                 : ", DFlash2 draft on copies";
            publish_tp_transport();
            return true;
        }
        tp_execution->staged_draft_collectives = false;
    }
    tp_execution->staged_draft_collectives = false;
    tp_transport_status.transport          = "copies";
    tp_transport_status.slot_bytes         = 0;
    tp_transport_status.storage.clear();
    publish_tp_transport();
    return true;
}

std::string ProgramImpl::recover_peer_transport() {
    if (!peer_mailbox || !peer_mailbox->hang_reported()) {
        throw std::logic_error("no tensor-parallel exchange timed out");
    }
    if (has_context_transaction() || pending_transaction_) {
        throw std::logic_error("the transport cannot step down during a context transaction");
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] < continuation_capacity ||
            requests[lane].lifecycle != Lifecycle::Empty) {
            throw std::logic_error("the transport cannot step down while a request holds a lane");
        }
    }
    // The timed-out poller gave up and the rest of the work retired: both devices are idle.
    if (peer) { peer->device.synchronize(); }
    device.synchronize();
    if (!degrade_peer_mailbox("while serving")) {
        throw std::logic_error("the tensor-parallel transport has nothing left to step down to");
    }
    // The Program holds no request and no retained context: the capture runs as at startup (its
    // StateImages, KV rows and execution-table rows are free, and zeroing every StateImage loses
    // nothing). A hang in a first launch steps down again inside it.
    prepare_graphs();
    return tp_transport_status.transport;
}

void ProgramImpl::set_peer_i32(Tensor& tensor, std::int32_t value) {
    if (!peer) { throw std::logic_error("tensor-parallel rank 1 is unavailable"); }
    const ScopedCurrentDevice rank1(peer->device.device);
    CUDA_CHECK(cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice,
                               peer->device.stream));
}

void ProgramImpl::project_score_tile_split(const Tensor& hidden, const Tensor& logits) {
    // The vocabulary-split output head over the staged columns, as project_split_output_head does
    // for one column: rank 1 copies rank 0's hidden once rank 0's stream has staged it, each rank
    // projects its half, and rank 0 gathers both halves into `logits`.
    const DeviceContext& rank1 = peer->device;
    // The staged columns are contiguous [rows, columns]; rank 1's persistent staging may have
    // more rows per column (Qwen4Exp stages the wide residual, then projects its mixed hidden).
    if (static_cast<std::int64_t>(peer->score_hidden.bytes()) <
            static_cast<std::int64_t>(hidden.bytes()) ||
        !hidden.is_contiguous()) {
        throw std::logic_error("tensor-parallel score staging is smaller than the tile");
    }
    Tensor peer_hidden(peer->score_hidden.data, hidden.dtype, {hidden.ne[0], hidden.ne[1]});
    CUDA_CHECK(cudaEventRecord(peer_events->inputs_ready(0), device.stream));
    {
        const ScopedCurrentDevice scope(rank1.device);
        CUDA_CHECK(cudaStreamWaitEvent(rank1.stream, peer_events->inputs_ready(0), 0));
        CUDA_CHECK(::ninfer::memcpy_device_async(peer_hidden.data, hidden.data, hidden.bytes(),
                                                 rank1.stream));
    }
    const execution::LinearParameters& head0 = parameters.text.output_head;
    const execution::LinearParameters& head1 = peer_parameters->text.output_head;
    const std::int32_t columns               = hidden.ne[1];
    const auto part0 =
        execution::workspace::tp_logits(work, head0.weight.n, head1.weight.n, columns, true);
    const auto part1 =
        execution::workspace::tp_logits(peer->work, head1.weight.n, head0.weight.n, columns, false);
    execution::output_logits_split_rank0({hidden, peer_hidden}, {&head0, &head1},
                                         {part0.partial, part1.partial}, logits, part0.staging,
                                         {&work, &peer->work}, *execution_context, *peer_events);
}

} // namespace ninfer::models::qwen3_5::detail
