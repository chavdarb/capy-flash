#pragma once
// The mailbox poller's epoch comparison (ops/kernel/peer_exchange.cuh), host side so a CPU test
// exercises the same code the kernels run. Each (slot, warp) epoch advances in lockstep on both
// ranks, so in normal operation `seen` trails `target` by at most one; the signed difference
// keeps the comparison correct across the uint32 wrap for any gap below 2^31.
#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_PEER_EPOCH_HD __host__ __device__
#else
#    define NINFER_PEER_EPOCH_HD
#endif

namespace ninfer::ops::detail {

// True once the peer's flag `seen` has reached `target`, wrap-safe.
NINFER_PEER_EPOCH_HD constexpr bool peer_epoch_reached(std::uint32_t seen,
                                                       std::uint32_t target) noexcept {
    return static_cast<std::int32_t>(seen - target) >= 0;
}

} // namespace ninfer::ops::detail

#undef NINFER_PEER_EPOCH_HD