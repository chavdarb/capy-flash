#pragma once

// The peer-access policy between the two tensor-parallel devices. One call decides the effective
// direct peer access for the pair and, when configuration disables it, actively clears any
// existing CUDA-context enablement on both devices (refresh both devices first, disable both
// directions, tolerate PeerAccessNotEnabled with its sticky error cleared).
//
// Header-only and free of CUDA: every driver operation is injected through PeerAccessOps and
// every classified status through PeerAccessStatuses, so the decision logic is host-testable
// with fakes. The real CUDA runtime binding lives in src/ops/common/allreduce.cu.

#include <string>
#include <utility>

namespace ninfer::ops {

struct PeerAccessResult {
    bool active                    = false;
    bool disabled_by_configuration = false;
    bool mapping_failed            = false;
    int failure_status             = 0;
    std::string warning;
};

namespace detail {

struct PeerAccessOps {
    int (*get_device)(int*);
    int (*set_device)(int);
    int (*synchronize_device)();
    int (*can_access_peer)(int*, int, int);
    int (*enable_peer)(int);
    int (*disable_peer_access)(int);
    int (*clear_last_error)();
    const char* (*error_name)(int);
    const char* (*error_string)(int);
};

struct PeerAccessStatuses {
    int success;
    int already_enabled;
    int not_enabled;
    int map_failed;
    int memory_allocation;
    int too_many_peers;
};

// The HostExchange host-to-device receive leg is a kernel only on the effective non-P2P path when
// NINFER_TP_XIN_KERNEL is not 0; with effective direct peer access the copy stays.
[[nodiscard]] constexpr bool host_exchange_receive_by_kernel(bool xin_kernel_enabled,
                                                             bool peer_access) noexcept {
    return xin_kernel_enabled && !peer_access;
}

inline std::string peer_device_label(int device) {
    return "device " + std::to_string(device);
}

inline std::string peer_pair_label(int device0, int device1) {
    return "devices " + std::to_string(device0) + " and " + std::to_string(device1);
}

inline std::string peer_error_text(const PeerAccessOps& ops, int status) {
    const char* name = ops.error_name != nullptr ? ops.error_name(status) : nullptr;
    const char* text = ops.error_string != nullptr ? ops.error_string(status) : nullptr;
    std::string out  = name != nullptr ? name : "unknown";
    out += ": ";
    out += text != nullptr ? text : "unknown error";
    return out;
}

inline void peer_append_warning(std::string& warning, const std::string& message) {
    if (!warning.empty()) { warning += "; "; }
    warning += message;
}

// clear_last_error is bound to cudaGetLastError(), which returns the sticky status it clears.
// A clear is success when it returns success or the status just observed by the operation being
// cleared; only a different return is an unexpected clearing failure.
inline void peer_clear_after(const PeerAccessOps& ops, const PeerAccessStatuses& statuses,
                             int observed, const std::string& subject, const char* operation,
                             std::string& warning) {
    const int cleared = ops.clear_last_error();
    if (cleared == statuses.success || cleared == observed) { return; }
    peer_append_warning(warning, std::string(operation) + " " + subject +
                                     ": clearing the sticky error failed with " +
                                     peer_error_text(ops, cleared));
}

inline void peer_restore_device(int previous, bool saved, const PeerAccessOps& ops,
                                const PeerAccessStatuses& statuses, const std::string& mode,
                                std::string& warning) {
    if (!saved) { return; }
    const int status = ops.set_device(previous);
    if (status == statuses.success) { return; }
    peer_append_warning(warning, mode + ": restoring " + peer_device_label(previous) +
                                     " failed: " + peer_error_text(ops, status));
    peer_clear_after(ops, statuses, status, peer_device_label(previous), mode.c_str(), warning);
}

inline void peer_rollback_enabled(const int pair[2], int enabled_count, const PeerAccessOps& ops,
                                  const PeerAccessStatuses& statuses, const std::string& mode,
                                  std::string& warning) {
    for (int done = 0; done < enabled_count; ++done) {
        const int set_status = ops.set_device(pair[done]);
        if (set_status != statuses.success) {
            peer_append_warning(warning, mode + ": rollback set_device " +
                                             peer_device_label(pair[done]) + " failed: " +
                                             peer_error_text(ops, set_status));
            peer_clear_after(ops, statuses, set_status, peer_device_label(pair[done]), mode.c_str(),
                             warning);
            continue;
        }
        const int disable_status = ops.disable_peer_access(pair[1 - done]);
        if (disable_status != statuses.success && disable_status != statuses.not_enabled) {
            peer_append_warning(warning, mode + ": rollback of " +
                                             peer_pair_label(pair[0], pair[1]) + " failed on " +
                                             peer_device_label(pair[done]) + ": " +
                                             peer_error_text(ops, disable_status));
        }
        peer_clear_after(ops, statuses, disable_status, peer_device_label(pair[done]),
                         mode.c_str(), warning);
    }
}

[[nodiscard]] inline PeerAccessResult apply_peer_access_policy(
    int tp, int device0, int device1, bool allow, const PeerAccessOps& ops,
    const PeerAccessStatuses& statuses) {
    PeerAccessResult result;
    if (tp != 2 || device0 < 0 || device1 < 0 || device0 == device1) { return result; }
    const int pair[2] = {device0, device1};
    const std::string mode =
        allow ? std::string("peer access enable") : std::string("peer access disable");

    int previous        = 0;
    const int saved_out = ops.get_device(&previous);
    const bool saved    = saved_out == statuses.success;
    std::string warning;
    if (!saved) {
        peer_append_warning(warning,
                            mode + ": saving the current device failed: " +
                                peer_error_text(ops, saved_out));
        peer_clear_after(ops, statuses, saved_out, "the current device", mode.c_str(), warning);
    }

    if (!allow) {
        // Configured disable: no probe and no enable; synchronize both devices, then clear the
        // context's peer enablement in both directions best-effort.
        for (int rank = 0; rank < 2; ++rank) {
            const int set_status = ops.set_device(pair[rank]);
            if (set_status != statuses.success) {
                peer_append_warning(warning, mode + ": set_device " +
                                                 peer_device_label(pair[rank]) + " failed: " +
                                                 peer_error_text(ops, set_status));
                peer_clear_after(ops, statuses, set_status, peer_device_label(pair[rank]),
                                 mode.c_str(), warning);
                continue;
            }
            const int sync_status = ops.synchronize_device();
            if (sync_status != statuses.success) {
                peer_append_warning(warning, mode + ": synchronizing " +
                                                 peer_device_label(pair[rank]) + " failed: " +
                                                 peer_error_text(ops, sync_status));
                peer_clear_after(ops, statuses, sync_status, peer_device_label(pair[rank]),
                                 mode.c_str(), warning);
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            const int set_status = ops.set_device(pair[rank]);
            if (set_status != statuses.success) {
                peer_append_warning(warning, mode + ": set_device " +
                                                 peer_device_label(pair[rank]) + " failed: " +
                                                 peer_error_text(ops, set_status));
                peer_clear_after(ops, statuses, set_status, peer_device_label(pair[rank]),
                                 mode.c_str(), warning);
                continue;
            }
            const int disable_status = ops.disable_peer_access(pair[1 - rank]);
            if (disable_status == statuses.success) { continue; }
            if (disable_status == statuses.not_enabled) {
                peer_clear_after(ops, statuses, disable_status,
                                 peer_pair_label(pair[0], pair[1]), mode.c_str(), warning);
                continue;
            }
            peer_append_warning(warning, mode + ": " + peer_pair_label(pair[0], pair[1]) +
                                             " failed on " + peer_device_label(pair[rank]) +
                                             ": " + peer_error_text(ops, disable_status));
            peer_clear_after(ops, statuses, disable_status, peer_device_label(pair[rank]),
                             mode.c_str(), warning);
        }
        peer_restore_device(previous, saved, ops, statuses, mode, warning);
        result.disabled_by_configuration = true;
        result.warning                   = std::move(warning);
        return result;
    }

    // Allowed path: probe both directions; only a symmetric pair is enabled; roll back any
    // already-enabled direction on a mapping/allocation/too-many-peers failure.
    int forward          = 0;
    int reverse          = 0;
    const int probe_out  = ops.can_access_peer(&forward, pair[0], pair[1]);
    if (probe_out != statuses.success) {
        peer_append_warning(warning, mode + ": probing " + peer_pair_label(pair[0], pair[1]) +
                                         " failed: " + peer_error_text(ops, probe_out));
        peer_clear_after(ops, statuses, probe_out, peer_pair_label(pair[0], pair[1]),
                         mode.c_str(), warning);
        peer_restore_device(previous, saved, ops, statuses, mode, warning);
        result.warning = std::move(warning);
        return result;
    }
    const int reverse_out = ops.can_access_peer(&reverse, pair[1], pair[0]);
    if (reverse_out != statuses.success) {
        peer_append_warning(warning, mode + ": probing " + peer_pair_label(pair[0], pair[1]) +
                                         " failed: " + peer_error_text(ops, reverse_out));
        peer_clear_after(ops, statuses, reverse_out, peer_pair_label(pair[0], pair[1]),
                         mode.c_str(), warning);
        peer_restore_device(previous, saved, ops, statuses, mode, warning);
        result.warning = std::move(warning);
        return result;
    }
    if (forward == 0 || reverse == 0) {
        peer_restore_device(previous, saved, ops, statuses, mode, warning);
        result.warning = std::move(warning);
        return result;
    }

    for (int rank = 0; rank < 2; ++rank) {
        const int set_status = ops.set_device(pair[rank]);
        if (set_status != statuses.success) {
            peer_append_warning(warning, mode + ": set_device " +
                                             peer_device_label(pair[rank]) + " failed: " +
                                             peer_error_text(ops, set_status));
            peer_clear_after(ops, statuses, set_status, peer_device_label(pair[rank]),
                             mode.c_str(), warning);
            peer_rollback_enabled(pair, rank, ops, statuses, mode, warning);
            peer_restore_device(previous, saved, ops, statuses, mode, warning);
            result.warning = std::move(warning);
            return result;
        }
        const int enable_status = ops.enable_peer(pair[1 - rank]);
        if (enable_status == statuses.success) { continue; }
        if (enable_status == statuses.already_enabled) {
            peer_clear_after(ops, statuses, enable_status, peer_pair_label(pair[0], pair[1]),
                             mode.c_str(), warning);
            continue;
        }
        const bool mapping_failure = enable_status == statuses.map_failed ||
                                     enable_status == statuses.memory_allocation ||
                                     enable_status == statuses.too_many_peers;
        peer_clear_after(ops, statuses, enable_status, peer_device_label(pair[rank]),
                         mode.c_str(), warning);
        peer_rollback_enabled(pair, rank, ops, statuses, mode, warning);
        if (!mapping_failure) {
            peer_append_warning(warning, mode + ": " + peer_pair_label(pair[0], pair[1]) +
                                             " failed on " + peer_device_label(pair[rank]) +
                                             ": " + peer_error_text(ops, enable_status));
        }
        peer_restore_device(previous, saved, ops, statuses, mode, warning);
        if (mapping_failure) {
            result.mapping_failed = true;
            result.failure_status = enable_status;
        }
        result.warning = std::move(warning);
        return result;
    }

    peer_restore_device(previous, saved, ops, statuses, mode, warning);
    result.active  = true;
    result.warning = std::move(warning);
    return result;
}

} // namespace detail
} // namespace ninfer::ops
