#pragma once

#include <string_view>

namespace ninfer::models::qwen3_5::detail {

enum class CapturedTransport { Copies, Host, Device };

// Only the Engine's bilateral enablement result qualifies device storage. Production passes no
// test override; the host-testable seam cannot override the opt-out, failed enablement or an
// unqualified model. Without a qualified device pair the pinned-host mailbox keeps serving every
// other requested Qwen shape (27B, Flash-Next and the other families' host transport).
constexpr CapturedTransport captured_transport(bool requested, bool peer_access, bool qualified,
                                               std::string_view test = "") noexcept {
    if (!requested) { return CapturedTransport::Copies; }
    if (peer_access && qualified && test != "host") { return CapturedTransport::Device; }
    return CapturedTransport::Host;
}

} // namespace ninfer::models::qwen3_5::detail
