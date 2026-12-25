#pragma once

// The tp 2 lane families' (Inkling 2, Glimmer) identical eager transport decision: without
// effective direct peer access the pinned-host HostExchange carries the collective; with it the
// direct path stays. Header-only and free of CUDA so the decision is host-tested.
namespace ninfer::models::lanes {

[[nodiscard]] constexpr bool tp2_uses_host_exchange(bool peer_access) noexcept {
    return !peer_access;
}

} // namespace ninfer::models::lanes
