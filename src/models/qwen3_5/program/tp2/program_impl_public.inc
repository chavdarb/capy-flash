// Class-body fragment of ProgramImpl (program/program_impl.h), included in its public section
// right after `workspace_plan`: the two-device (tp 2) runtime. The position matters: rank 1's
// storage and the mailbox are declared before rank 0's storage and the graph families so that
// they are destroyed after them. Not a header.

public:
// Tensor-parallel rank 1 (width 2 only). It holds rank 0's workspace layout (with Vision, only
// the tower's rank holds the encode region; WorkspacePlan::rank_capacity) and rank 0's
// persistent layout without the masked drafter's state (SequencePlanImpl::peer_persistent) on
// ExecutionContext::dev[1]; its KV page pools, KV execution tables and StateImages are mirrors
// that rank 0's pools drive, so rank 0's bookkeeping names both ranks' storage. Rank 1 reads
// the Text and MTP KV, the GDN/hidden StateImages, its ReplaySSM records, the prefill hidden
// and KV rows, and the ordinary, MTP or DFlash2 decode frame. Declared before rank 0's
// storage so it is destroyed after it: rank 0's execution tables hold rank 1's row leases
// until they are destroyed, and rank 0's graphs hold rank 1 nodes and events.
struct PeerRuntime {
    PeerRuntime(DeviceContext& device, const SequencePlanImpl& plan);

    [[nodiscard]] static const PersistentLayout& layout(const SequencePlanImpl& plan);

    DeviceContext& device;
    std::unique_ptr<ElasticArena> elastic_arena; // as ProgramImpl::elastic_arena
    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    std::unique_ptr<qwen3_5::DecoderState> decoder;
    std::unique_ptr<qwen3_5::StateImageDevicePool> state_images;
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    // As ProgramImpl::replay_records_at / replay_fold_at, rank 1's.
    std::array<std::optional<GdnReplayRecords>, qwen3_5::kReplayWidths> replay_records_at;
    std::array<std::optional<ops::GdnReplayFoldPlan>, qwen3_5::kReplayWidths> replay_fold_at;
    qwen3_5::RoundState io;
    Tensor prefill_hidden;
    // Causal scoring only: rank 1's copy of the staged hidden columns, the input of its half
    // of the vocabulary-split output head.
    Tensor score_hidden;
    // Views rank 1's ordinary decode frame; empty under a speculative backend.
    execution::OrdinaryPeerFrame ordinary;
    // The split DFlash2 drafter (load/sharding.h): rank 1's drafter state (its DFlash rings
    // live in state_images, mirrored with rank 0's) and its drafter operands, bound by
    // bind_tensor_parallel_execution(); empty otherwise.
    std::optional<DFlashPersistentState> dflash;
    std::optional<execution::DFlashPeerDrafter> drafter;
    // Qwen4Exp: rank 1's in-place expert table (the odd expert IDs) and its decode PLE rows
    // (empty otherwise); construct_qwen4 fills and binds them.
    Tensor qwen4_expert_table;
    Tensor qwen4_decode_ple_rows;
    Tensor qwen4_ple_record; // MTP rounds: rank 1's PLE convolution inputs
    // Resident experts: rank 1's pool and divisor copy (its table is qwen4_expert_table).
    std::array<std::byte*, 4> qwen4_resident_pool{};
    float* qwen4_resident_divisors = nullptr;
    std::vector<std::byte*> qwen4_resident_a16; // one region per A16 layer
    // Offloaded experts: rank 1's slot pool, slot table and divisor copy.
    std::array<std::byte*, 4> qwen4_cache_pool{};
    std::int32_t* qwen4_cache_table   = nullptr;
    float* qwen4_cache_divisors       = nullptr;
    std::int32_t* qwen4_stream_tables = nullptr; // prefill streaming tables
    // Miss-split share on rank 1: residency mirror, reads, staged scratch.
    std::int32_t* qwen4_cache_mirror = nullptr;
    std::int32_t* qwen4_cache_reads  = nullptr;
    std::int64_t* qwen4_slot_offsets = nullptr; // ggml block banks (Qwen4PersistentLayout)
    std::int32_t* qwen4_stage_table  = nullptr;
    std::int32_t* qwen4_stage_picks  = nullptr;
    std::array<std::byte*, 4> qwen4_staging{};
    // Split draft shortlist: rank 1's gathered head rows (code, high, scale planes).
    std::array<std::byte*, 3> qwen4_draft_planes{};
};

ExecutionContext* execution_context          = nullptr;
const execution::Parameters* peer_parameters = nullptr;
std::unique_ptr<PeerRuntime> peer;
// Host tier at tp 2: rank 1's half of every context transfer runs on its transfer stream.
// peer_transfer_order_ orders each one after rank 1's compute stream (the mirrored pools
// record and wait it).
std::optional<CudaCompletionEvent> peer_transfer_order_;
// The captured all-reduces' mailbox transport (tp 2 with CUDA Graphs, unless disabled), host
// or peer-VRAM storage, attached to peer_events. Declared before peer_events, which points to
// it, and before the graph families, whose kernels address its slab: both are destroyed first.
std::optional<ops::PeerMailbox> peer_mailbox;
// The packed prefill exchange, attached to peer_events. On the Pinned route it serves ordinary
// eager all-reduces plus packed prefill (without P2P, with elastic KV, or NINFER_TP_HOST_EXCHANGE=1).
// On the DirectColumns route (Qwen4 with Engine-effective peer access and no pinned route) it
// serves only packed prefill and holds no pinned payload buffers. Declared before peer_events,
// which points to it.
std::optional<ops::HostExchange> host_exchange;
// The split-phase sums' direct-copy lanes, attached to peer_events with peer access and no Pinned
// HostExchange (NINFER_TP_PEER_OVERLAP=force: also without P2P); PeerLanes may coexist with a
// DirectColumns HostExchange, which serves only packed prefill. Declared before peer_events, which
// points to it.
std::optional<ops::PeerLanes> peer_lanes;
std::optional<ops::PeerEvents> peer_events;
// The side streams of the tp 2 GDN gating overlap. Declared before the graph families,
// which capture work on its streams and events: they are destroyed first.
std::optional<execution::GdnGatingOverlap> gdn_gating_overlap;
std::optional<DecodeGraphPeerBridge> graph_bridge;
std::optional<execution::TpExecution> tp_execution;
// Filled at construction: which transport the captured all-reduces ended up with. Worker-owned;
// external readers copy the published snapshot below instead.
TpTransportStatus tp_transport_status;
// publish_tp_transport()'s immutable snapshot of tp_transport_status, never null: the worker
// replaces it at startup and after every step-down, so Program::tp_transport() copies a stable
// status without racing the worker's mutations.
std::atomic<std::shared_ptr<const TpTransportStatus>> tp_transport_published{
    std::make_shared<const TpTransportStatus>()};

// Creates a fresh mailbox in `storage` with the given slot and gather sizes and attaches it.
// A Device-first startup attempt that fails recoverably or whose probe rejects it is detached,
// destroyed and replaced by an ordinary Host mailbox with the same sizes and the normal startup
// Host probe policy; if that replacement also fails recoverably, the transport stays on copies
// and both causes are recorded. A Host-first setup error propagates unless allow_setup_fallback is set,
// and a rejected Host-first probe goes to copies. A failed synchronization of either rank or a
// fatal CUDA error stops startup/recovery and reports the original cause with its CUDA status.
// Used at startup and, without probing and with setup fallback enabled, by degrade_peer_mailbox() for fresh
// replacement mailboxes.
void start_peer_mailbox(std::size_t slot_bytes, std::size_t wide_slot_bytes,
                        ops::MailboxStorage storage, bool probe = true,
                        bool allow_setup_fallback = false, std::size_t gather_bytes = 0);
// Exchanges BF16 and FP32 probe payloads inside a two-device graph before any decode graph is
// captured, replayed several times (epoch advance and two-slot reuse, no host reset) with a skew
// on one rank and a wide-slot exchange when the mailbox carries wide slots. A hang (WSL2's GPU
// virtualization is the known case), a wrong sum, an unselected exchange or a slow round trip
// records a reason naming the mailbox storage, detaches and destroys the mailbox and returns
// false (peer_events then uses the staged copies unless start_peer_mailbox() tries a Host
// replacement). A failed P2P-attribute diagnostic query is cleared and leaves
// native_atomic_supported at -1; a fatal execution error in the query propagates.
// NINFER_TP_MAILBOX_PROBE=off skips the Host probe, =fail runs every probe with a
// missing peer and =fail-device runs only the Device probe (test aids).
bool probe_peer_mailbox();

// Called by prepare_graphs() after a mailbox exchange timed out in a graph's first launch (and
// by recover_peer_transport() after one timed out while serving), with both devices idle:
// discards every captured graph before destroying the mailbox, records a reason naming the
// failed storage, and steps the transport down once. A Device ordinary mailbox steps to a fresh
// full Host mailbox (same slots and gather slab), then the copies; a Device speculative mailbox
// steps to a fresh Host mailbox with the MTP/DFlash2 draft phase on copies and no gather slab,
// then the copies. A Host speculative mailbox keeps the full Host -> draft on copies -> copies
// chain; a Host ordinary mailbox steps directly to copies. `when` completes the recorded reason
// ("<storage> mailbox exchange timed out <when>"). Returns false when nothing is left to step
// down to. The replacement mailbox is fresh: the hung one's words have diverged.
bool degrade_peer_mailbox(std::string_view when);

// Publishes tp_transport_status as the snapshot Program::tp_transport() copies. Worker-side
// only, where the status becomes final for external readers: the end of
// construct_tensor_parallel() and of every degrade_peer_mailbox() step-down (start_peer_mailbox
// and probe_peer_mailbox mutate only inside those).
void publish_tp_transport();

[[nodiscard]] bool tensor_parallel() const noexcept { return peer != nullptr; }

// The Parameters that hold the Vision tower: rank 1's when it holds the tower, else rank 0's.
[[nodiscard]] const execution::Parameters& vision_parameters() const noexcept {
    return vision_rank == 1 && peer_parameters != nullptr ? *peer_parameters : parameters;
}

[[nodiscard]] const execution::TpExecution* tp_binding() const noexcept {
    return tp_execution ? &*tp_execution : nullptr;
}

[[nodiscard]] const DecodeGraphPeerBridge* graph_peer_bridge() const noexcept {
    return graph_bridge ? &*graph_bridge : nullptr;
}

// A prefill call's copy of tp_execution naming `sequence`'s rank-1 MTP KV row; empty at
// width 1.
[[nodiscard]] std::optional<execution::TpExecution>
prefill_tp_binding(const SequenceState& sequence) const;

// MemorySummary::cuda_graph_observed_bytes, measured once by prepare_graphs().
std::array<std::size_t, 2> graph_observed_bytes{};
