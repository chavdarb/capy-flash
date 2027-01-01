// The mailbox poller's wrap-safe epoch compare (ops/kernel/peer_epoch.h), host only: the same
// constexpr helper the peer_exchange.cuh pollers wait on. Epochs advance in lockstep per slot
// and warp, so normal operation differs by at most one; the compare must stay correct across
// the uint32 wrap. Checked against an independent uint64 modular oracle.

#include "ops/kernel/peer_epoch.h"

#include <cstdint>
#include <iostream>
#include <string>

namespace {

using ninfer::ops::detail::peer_epoch_reached;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// Independent oracle: the unsigned modular distance from target to seen in uint64; reached
// when that distance is below half the epoch space (a signed gap below 2^31).
bool reference_reached(std::uint32_t seen, std::uint32_t target) {
    const std::uint64_t space = 0x100000000ULL;
    const std::uint64_t gap   = (static_cast<std::uint64_t>(seen) + space - target) % space;
    return gap < space / 2;
}

int check_pair(std::uint32_t seen, std::uint32_t target) {
    const std::string label = "seen=" + std::to_string(seen) + " target=" + std::to_string(target);
    return check(peer_epoch_reached(seen, target) == reference_reached(seen, target),
                 label + ": differs from the modular oracle");
}

} // namespace

int main() {
    int failures                = 0;
    constexpr std::uint32_t max = UINT32_MAX;
    // 1. Equal epochs are reached, including at the wrap point and the sign boundary.
    for (const std::uint32_t e : {0u, 1u, 0x7FFFFFFFu, 0x80000000u, max - 1, max}) {
        failures += check(peer_epoch_reached(e, e), "equal epochs not reached");
    }
    // 2. One behind is not reached, one ahead is reached -- also across the wrap.
    failures += check(!peer_epoch_reached(0u, 1u), "one behind reached");
    failures += check(!peer_epoch_reached(max - 1, max), "one behind reached near max");
    failures += check(!peer_epoch_reached(max, 0u), "one behind across the wrap reached");
    failures += check(peer_epoch_reached(1u, 0u), "one ahead not reached");
    failures += check(peer_epoch_reached(0u, max), "one ahead across the wrap not reached");
    // 3. The signed-gap boundary: 2^31 - 1 ahead is reached, 2^31 ahead is not.
    failures += check(peer_epoch_reached(0x7FFFFFFFu, 0u), "gap 2^31-1 not reached");
    failures += check(!peer_epoch_reached(0x80000000u, 0u), "gap 2^31 reached");
    failures +=
        check(peer_epoch_reached(0u, 0x80000001u), "gap 2^31-1 across the wrap not reached");
    failures += check(!peer_epoch_reached(0u, 0x80000000u), "gap 2^31 across the wrap reached");
    // 4. Targets around the wrap and the sign boundary against every interesting gap, against
    //    the modular oracle (seen = target + gap, wrapping).
    const std::uint32_t targets[] = {0u,          1u,          2u,      0x7FFFFFFEu,
                                     0x7FFFFFFFu, 0x80000000u, max - 1, max};
    const std::uint32_t gaps[]    = {0u,          1u,          2u,      0x7FFFFFFEu, 0x7FFFFFFFu,
                                     0x80000000u, 0x80000001u, max - 1, max};
    for (const std::uint32_t target : targets) {
        for (const std::uint32_t gap : gaps) { failures += check_pair(target + gap, target); }
    }
    static_assert(peer_epoch_reached(0u, UINT32_MAX));
    static_assert(!peer_epoch_reached(UINT32_MAX, 0u));
    static_assert(peer_epoch_reached(7u, 7u));
    std::cout << (failures != 0 ? "FAIL" : "OK") << " peer_epoch\n";
    return failures != 0 ? 1 : 0;
}