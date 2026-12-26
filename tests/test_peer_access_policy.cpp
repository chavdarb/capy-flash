// The tp 2 peer-access policy (ops/common/peer_access_policy.h), host only with fake driver ops.
// The decision logic is CUDA-free; the fakes record every callback in order, model per-direction
// enablement and the sticky last error, and inject driver statuses.

#include "ops/common/peer_access_policy.h"

#include <array>
#include <exception>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using ninfer::ops::PeerAccessResult;
using ninfer::ops::detail::PeerAccessOps;
using ninfer::ops::detail::PeerAccessStatuses;
using ninfer::ops::detail::apply_peer_access_policy;
using ninfer::ops::detail::host_exchange_receive_by_kernel;

static_assert(host_exchange_receive_by_kernel(true, false));
static_assert(!host_exchange_receive_by_kernel(true, true));
static_assert(!host_exchange_receive_by_kernel(false, false));
static_assert(!host_exchange_receive_by_kernel(false, true));

constexpr int kSuccess          = 0;
constexpr int kAlreadyEnabled   = 704;
constexpr int kNotEnabled       = 705;
constexpr int kMapFailed        = 801;
constexpr int kMemoryAllocation = 802;
constexpr int kTooManyPeers     = 803;
constexpr int kUnexpected       = 999;

struct FakeDriver {
    std::vector<std::string> calls;
    int current_device = 0;
    // enabled[from][peer]: direct peer access state.
    std::array<std::array<bool, 2>, 2> enabled{};
    int sticky_error = kSuccess;

    int get_device_status = kSuccess;
    std::array<int, 4> set_device_status{kSuccess, kSuccess, kSuccess, kSuccess};
    std::array<int, 4> sync_status{kSuccess, kSuccess, kSuccess, kSuccess};
    // Indexed by direction: 0 is 0 -> 1, 1 is 1 -> 0.
    std::array<int, 2> can_status{kSuccess, kSuccess};
    std::array<int, 2> can_value{1, 1};
    // Indexed by the current device (the enabling/disabling side).
    std::array<int, 2> enable_status{kSuccess, kSuccess};
    std::array<int, 2> disable_status{kSuccess, kSuccess};
    // >= 0 forces clear_last_error() to return this status.
    int clear_override = -1;

    std::map<int, std::string> names;
    std::map<int, std::string> texts;

    FakeDriver() {
        names = {{kSuccess, "cudaSuccess"},
                 {kAlreadyEnabled, "cudaErrorPeerAccessAlreadyEnabled"},
                 {kNotEnabled, "cudaErrorPeerAccessNotEnabled"},
                 {kMapFailed, "cudaErrorMapBufferObjectFailed"},
                 {kMemoryAllocation, "cudaErrorMemoryAllocation"},
                 {kTooManyPeers, "cudaErrorTooManyPeers"},
                 {kUnexpected, "cudaErrorInjectedFailure"}};
        texts = {{kSuccess, "no error"},
                 {kAlreadyEnabled, "peer access is already enabled"},
                 {kNotEnabled, "peer access is not enabled"},
                 {kMapFailed, "failed to map peer buffer"},
                 {kMemoryAllocation, "out of memory"},
                 {kTooManyPeers, "too many peers"},
                 {kUnexpected, "injected unexpected failure"}};
    }

    [[nodiscard]] int direction(int device, int peer) const {
        return device == 0 && peer == 1 ? 0 : 1;
    }

    [[nodiscard]] bool has_call(const std::string& prefix) const {
        for (const std::string& call : calls) {
            if (call.rfind(prefix, 0) == 0) { return true; }
        }
        return false;
    }

    [[nodiscard]] int count_call(const std::string& prefix) const {
        int count = 0;
        for (const std::string& call : calls) {
            if (call.rfind(prefix, 0) == 0) { ++count; }
        }
        return count;
    }
};

FakeDriver& fake() {
    static FakeDriver driver;
    return driver;
}

void reset_fake(int current_device = 0) {
    fake() = FakeDriver{};
    fake().current_device = current_device;
}

int fake_get_device(int* device) {
    FakeDriver& f = fake();
    f.calls.push_back("get_device");
    if (f.get_device_status != kSuccess) {
        f.sticky_error = f.get_device_status;
        return f.get_device_status;
    }
    *device = f.current_device;
    return kSuccess;
}

int fake_set_device(int device) {
    FakeDriver& f = fake();
    f.calls.push_back("set_device:" + std::to_string(device));
    const int status = device >= 0 && device < 4 ? f.set_device_status[device] : kSuccess;
    if (status == kSuccess) {
        f.current_device = device;
    } else {
        f.sticky_error = status;
    }
    return status;
}

int fake_synchronize_device() {
    FakeDriver& f = fake();
    f.calls.push_back("synchronize:" + std::to_string(f.current_device));
    const int device = f.current_device;
    const int status = device >= 0 && device < 4 ? f.sync_status[device] : kSuccess;
    if (status != kSuccess) { f.sticky_error = status; }
    return status;
}

int fake_can_access_peer(int* can_access, int device, int peer) {
    FakeDriver& f = fake();
    f.calls.push_back("can_access_peer:" + std::to_string(device) + "->" + std::to_string(peer));
    const int index  = f.direction(device, peer);
    const int status = f.can_status[index];
    if (status == kSuccess) {
        *can_access = f.can_value[index];
    } else {
        f.sticky_error = status;
    }
    return status;
}

int fake_enable_peer(int peer) {
    FakeDriver& f   = fake();
    const int from  = f.current_device;
    f.calls.push_back("enable_peer:" + std::to_string(from) + "->" + std::to_string(peer));
    const int status = from >= 0 && from < 2 ? f.enable_status[from] : kSuccess;
    if (from >= 0 && from < 2 && peer >= 0 && peer < 2 &&
        (status == kSuccess || status == kAlreadyEnabled)) {
        f.enabled[from][peer] = true;
    }
    if (status != kSuccess) { f.sticky_error = status; }
    return status;
}

int fake_disable_peer_access(int peer) {
    FakeDriver& f   = fake();
    const int from  = f.current_device;
    f.calls.push_back("disable_peer_access:" + std::to_string(from) + "->" + std::to_string(peer));
    const int status = from >= 0 && from < 2 ? f.disable_status[from] : kSuccess;
    if (from >= 0 && from < 2 && peer >= 0 && peer < 2 && status == kSuccess) {
        f.enabled[from][peer] = false;
    }
    if (status != kSuccess) { f.sticky_error = status; }
    return status;
}

int fake_clear_last_error() {
    FakeDriver& f = fake();
    f.calls.push_back("clear_last_error");
    const int returned = f.clear_override >= 0 ? f.clear_override : f.sticky_error;
    f.sticky_error     = kSuccess;
    return returned;
}

const char* fake_error_name(int status) {
    FakeDriver& f = fake();
    f.calls.push_back("error_name:" + std::to_string(status));
    const auto it = f.names.find(status);
    return it != f.names.end() ? it->second.c_str() : "cudaErrorUnknown";
}

const char* fake_error_string(int status) {
    FakeDriver& f = fake();
    f.calls.push_back("error_string:" + std::to_string(status));
    const auto it = f.texts.find(status);
    return it != f.texts.end() ? it->second.c_str() : "unknown error";
}

PeerAccessOps make_ops() {
    return PeerAccessOps{fake_get_device,
                         fake_set_device,
                         fake_synchronize_device,
                         fake_can_access_peer,
                         fake_enable_peer,
                         fake_disable_peer_access,
                         fake_clear_last_error,
                         fake_error_name,
                         fake_error_string};
}

PeerAccessStatuses make_statuses() {
    return PeerAccessStatuses{kSuccess,   kAlreadyEnabled,   kNotEnabled,
                              kMapFailed, kMemoryAllocation, kTooManyPeers};
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check_default_inactive(const PeerAccessResult& result, const std::string& label) {
    int failures = 0;
    failures += check(!result.active, label + ": active");
    failures += check(!result.disabled_by_configuration, label + ": disabled_by_configuration");
    failures += check(!result.mapping_failed, label + ": mapping_failed");
    failures += check(result.failure_status == 0, label + ": failure_status");
    failures += check(result.warning.empty(), label + ": warning not empty");
    return failures;
}

int check_fields(const PeerAccessResult& result, bool active, bool disabled,
                 bool mapping_failed, int failure_status, const std::string& label) {
    int failures = 0;
    failures += check(result.active == active, label + ": active");
    failures += check(result.disabled_by_configuration == disabled,
                      label + ": disabled_by_configuration");
    failures += check(result.mapping_failed == mapping_failed, label + ": mapping_failed");
    failures += check(result.failure_status == failure_status, label + ": failure_status");
    return failures;
}

int check_warning(const PeerAccessResult& result, const std::vector<std::string>& needles,
                  const std::string& label) {
    int failures = 0;
    failures += check(!result.warning.empty(), label + ": warning empty");
    for (const std::string& needle : needles) {
        failures += check(result.warning.find(needle) != std::string::npos,
                          label + ": warning lacks '" + needle + "': " + result.warning);
    }
    return failures;
}

int check_calls(const std::vector<std::string>& expected, const std::string& label) {
    const std::vector<std::string>& actual = fake().calls;
    if (actual == expected) { return 0; }
    std::string message = label + ": call order differs\n  expected:";
    for (const std::string& call : expected) { message += " " + call; }
    message += "\n  actual:";
    for (const std::string& call : actual) { message += " " + call; }
    return check(false, message);
}

} // namespace

int main() {
    const PeerAccessOps ops           = make_ops();
    const PeerAccessStatuses statuses = make_statuses();
    int failures                      = 0;

    // HostExchange receive-leg predicate: the kernel runs only on the effective non-P2P path
    // with the xin kernel enabled, so a capable pair configured off takes it exactly like a
    // non-P2P board.
    failures += check(host_exchange_receive_by_kernel(true, false),
                      "receive predicate: xin on, no peer access");
    failures += check(!host_exchange_receive_by_kernel(true, true),
                      "receive predicate: xin on, peer access");
    failures += check(!host_exchange_receive_by_kernel(false, false),
                      "receive predicate: xin off, no peer access");
    failures += check(!host_exchange_receive_by_kernel(false, true),
                      "receive predicate: xin off, peer access");

    // Disabled tp 2, clean disable: no probe and no enable; save device, synchronize both devices,
    // disable both directions, restore the previous device.
    {
        reset_fake(0);
        const PeerAccessResult result =
            apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        failures += check_fields(result, false, true, false, 0, "disabled clean");
        failures += check(result.warning.empty(), "disabled clean: warning");
        failures += check(!fake().has_call("can_access_peer"), "disabled clean: probe called");
        failures += check(!fake().has_call("enable_peer"), "disabled clean: enable called");
        failures += check_calls({"get_device",
                                 "set_device:0",
                                 "synchronize:0",
                                 "set_device:1",
                                 "synchronize:1",
                                 "set_device:0",
                                 "disable_peer_access:0->1",
                                 "set_device:1",
                                 "disable_peer_access:1->0",
                                 "set_device:0"},
                                "disabled clean");
        failures += check(!fake().enabled[0][1] && !fake().enabled[1][0],
                          "disabled clean: directions still enabled");
        failures += check(fake().current_device == 0, "disabled clean: device not restored");
    }

    // Disabled tp 2, PeerAccessNotEnabled tolerated: cudaGetLastError returns the just-observed
    // not-enabled status and clears it; no warning.
    {
        reset_fake(0);
        fake().disable_status = {kNotEnabled, kNotEnabled};
        const PeerAccessResult result =
            apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        failures += check_fields(result, false, true, false, 0, "disabled not_enabled");
        failures += check(result.warning.empty(), "disabled not_enabled: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "disabled not_enabled: clear_last_error calls");
        failures += check(!fake().has_call("can_access_peer") &&
                              !fake().has_call("enable_peer"),
                          "disabled not_enabled: probe or enable called");
        failures += check(fake().sticky_error == kSuccess,
                          "disabled not_enabled: sticky error left set");
        failures += check(fake().current_device == 0,
                          "disabled not_enabled: device not restored");
    }

    // Disabled tp 2, PeerAccessNotEnabled tolerated when the clear returns success.
    {
        reset_fake(0);
        fake().disable_status = {kNotEnabled, kNotEnabled};
        fake().clear_override = kSuccess;
        const PeerAccessResult result =
            apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        failures += check_fields(result, false, true, false, 0,
                                 "disabled not_enabled clear success");
        failures += check(result.warning.empty(),
                          "disabled not_enabled clear success: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "disabled not_enabled clear success: clear_last_error calls");
        failures += check(fake().current_device == 0,
                          "disabled not_enabled clear success: device not restored");
    }

    // Disabled tp 2, synchronization failure on device 1 warns, continues best-effort, and
    // restores the previous device.
    {
        reset_fake(0);
        fake().sync_status[1] = kUnexpected;
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, "disabled sync failure: threw");
        failures += check_fields(result, false, true, false, 0, "disabled sync failure");
        failures += check_warning(result, {"device 1", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "disabled sync failure");
        failures += check(fake().count_call("disable_peer_access") == 2 &&
                              fake().has_call("disable_peer_access:0->1") &&
                              fake().has_call("disable_peer_access:1->0"),
                          "disabled sync failure: did not continue to both directions");
        failures += check(!fake().has_call("can_access_peer") &&
                              !fake().has_call("enable_peer"),
                          "disabled sync failure: probe or enable called");
        failures += check(fake().current_device == 0,
                          "disabled sync failure: device not restored");
    }

    // Disabled tp 2, unexpected disable failure on one direction warns naming the device and
    // error, clears the sticky error, continues to the other direction, and restores the device.
    {
        reset_fake(0);
        fake().disable_status = {kUnexpected, kSuccess};
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, "disabled disable failure: threw");
        failures += check_fields(result, false, true, false, 0, "disabled disable failure");
        failures += check_warning(result, {"device 0", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "disabled disable failure");
        failures += check(fake().count_call("disable_peer_access") == 2 &&
                              fake().has_call("disable_peer_access:1->0"),
                          "disabled disable failure: did not continue to the other direction");
        failures += check(fake().sticky_error == kSuccess,
                          "disabled disable failure: sticky error left set");
        failures += check(fake().current_device == 0,
                          "disabled disable failure: device not restored");
    }

    // Disabled tp 2, clear_last_error returning a status different from both success and the
    // observed status is an unexpected clearing failure and appends a warning.
    {
        reset_fake(0);
        fake().disable_status = {kNotEnabled, kNotEnabled};
        fake().clear_override = kUnexpected;
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, "disabled clear failure: threw");
        failures += check_fields(result, false, true, false, 0, "disabled clear failure");
        failures += check_warning(result, {"devices 0 and 1", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "disabled clear failure");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "disabled clear failure: clear_last_error calls");
        failures += check(fake().current_device == 0,
                          "disabled clear failure: device not restored");
    }

    // Allowed tp 2, both directions supported: probe both, enable both, restore the device.
    {
        reset_fake(0);
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, true, false, false, 0, "allowed success");
        failures += check(result.warning.empty(), "allowed success: warning");
        failures += check(fake().enabled[0][1] && fake().enabled[1][0],
                          "allowed success: directions not enabled");
        failures += check_calls({"get_device",
                                 "can_access_peer:0->1",
                                 "can_access_peer:1->0",
                                 "set_device:0",
                                 "enable_peer:0->1",
                                 "set_device:1",
                                 "enable_peer:1->0",
                                 "set_device:0"},
                                "allowed success");
        failures += check(fake().current_device == 0, "allowed success: device not restored");
    }

    // Allowed tp 2, already enabled with a matching sticky clear: active with no warning.
    {
        reset_fake(0);
        fake().enable_status = {kAlreadyEnabled, kAlreadyEnabled};
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, true, false, false, 0, "already enabled");
        failures += check(result.warning.empty(), "already enabled: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "already enabled: clear_last_error calls");
        failures += check(fake().current_device == 0, "already enabled: device not restored");
    }

    // Allowed tp 2, already enabled with a clear returning success: no warning.
    {
        reset_fake(0);
        fake().enable_status  = {kAlreadyEnabled, kAlreadyEnabled};
        fake().clear_override = kSuccess;
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, true, false, false, 0, "already enabled clear success");
        failures += check(result.warning.empty(),
                          "already enabled clear success: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "already enabled clear success: clear_last_error calls");
        failures += check(fake().current_device == 0,
                          "already enabled clear success: device not restored");
    }

    // Allowed tp 2, unexpected clear return after AlreadyEnabled: warnings accumulate and the
    // pair stays active.
    {
        reset_fake(0);
        fake().enable_status  = {kAlreadyEnabled, kAlreadyEnabled};
        fake().clear_override = kUnexpected;
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, "already enabled clear failure: threw");
        failures += check_fields(result, true, false, false, 0, "already enabled clear failure");
        failures += check_warning(result, {"cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "already enabled clear failure");
        failures += check(result.warning.find("; ") != std::string::npos,
                          "already enabled clear failure: warnings did not accumulate");
        failures += check(fake().current_device == 0,
                          "already enabled clear failure: device not restored");
    }

    // Allowed tp 2, restore failure after enabling both directions warns and still stays active.
    {
        reset_fake(0);
        fake().current_device       = 2;
        fake().set_device_status[2] = kUnexpected;
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, true, false, false, 0, "allowed restore failure");
        failures += check(fake().enabled[0][1] && fake().enabled[1][0],
                          "allowed restore failure: directions not enabled");
        failures += check_warning(result, {"device 2", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "allowed restore failure");
    }

    // Allowed tp 2, capability probe failure warns, restores the device, and returns inactive.
    {
        reset_fake(0);
        fake().can_status[0] = kUnexpected;
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, false, false, false, 0, "probe failure");
        failures += check_warning(result, {"devices 0 and 1", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "probe failure");
        failures += check(!fake().has_call("enable_peer"),
                          "probe failure: enable called");
        failures += check(fake().current_device == 0, "probe failure: device not restored");
    }

    // Allowed tp 2, asymmetric capability: zero enable calls, inactive, no warning.
    for (const int asymmetric : {0, 1}) {
        reset_fake(0);
        fake().can_value[asymmetric] = 0;
        const std::string label = "asymmetric probe " + std::to_string(asymmetric);
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(result, false, false, false, 0, label);
        failures += check(result.warning.empty(), label + ": warning not empty");
        failures += check(fake().count_call("can_access_peer") == 2, label + ": probe calls");
        failures += check(!fake().has_call("enable_peer"), label + ": enable called");
        failures += check(!fake().enabled[0][1] && !fake().enabled[1][0],
                          label + ": direction enabled");
        failures += check(fake().current_device == 0, label + ": device not restored");
    }

    // A failure selecting the first device has no direction to roll back.
    {
        reset_fake(2);
        fake().set_device_status[0] = kUnexpected;
        const auto result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        const std::string label = "first set_device failure";
        failures += check_fields(result, false, false, false, 0, label);
        failures += check_warning(result, {"device 0", "cudaErrorInjectedFailure"}, label);
        failures += check(!fake().has_call("enable_peer") &&
                              !fake().has_call("disable_peer_access"),
                          label + ": unexpected peer access change");
        failures += check(fake().sticky_error == kSuccess, label + ": sticky error left set");
        failures += check(fake().current_device == 2, label + ": device not restored");
    }

    // If selecting the second device fails, undo 0 -> 1 before restoring the original device.
    for (const bool rollback_fails : {false, true}) {
        reset_fake(2);
        fake().set_device_status[1] = kUnexpected;
        if (rollback_fails) { fake().disable_status[0] = kMemoryAllocation; }
        const auto result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        const std::string label = rollback_fails ? "second set_device and rollback failure"
                                                 : "second set_device failure";
        failures += check_fields(result, false, false, false, 0, label);
        failures += check_warning(result, {"device 1", "cudaErrorInjectedFailure"}, label);
        if (rollback_fails) {
            failures += check_warning(result, {"rollback", "device 0", "cudaErrorMemoryAllocation"},
                                      label);
        }
        failures += check(fake().count_call("enable_peer") == 1, label + ": enable count");
        failures += check(fake().count_call("disable_peer_access:0->1") == 1,
                          label + ": expected one rollback");
        failures += check(fake().enabled[0][1] == rollback_fails && !fake().enabled[1][0],
                          label + ": unexpected peer state");
        failures += check(fake().sticky_error == kSuccess, label + ": sticky error left set");
        failures += check(fake().current_device == 2, label + ": device not restored");
    }

    // Allowed tp 2, each mapping-failure class rolls back the already-enabled direction and
    // reports mapping_failed with the failing status.
    for (const int failure : {kMapFailed, kMemoryAllocation, kTooManyPeers}) {
        reset_fake(0);
        fake().enable_status = {kSuccess, failure};
        const std::string label = "mapping failure " + std::to_string(failure);
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, label + ": threw");
        failures += check_fields(result, false, false, true, failure, label);
        failures += check(result.warning.empty(),
                          label + ": unexpected warning: " + result.warning);
        failures += check(!fake().enabled[0][1] && !fake().enabled[1][0],
                          label + ": enabled direction not rolled back");
        failures += check_calls({"get_device",
                                 "can_access_peer:0->1",
                                 "can_access_peer:1->0",
                                 "set_device:0",
                                 "enable_peer:0->1",
                                 "set_device:1",
                                 "enable_peer:1->0",
                                 "clear_last_error",
                                 "set_device:0",
                                 "disable_peer_access:0->1",
                                 "clear_last_error",
                                 "set_device:0"},
                                label);
        failures += check(fake().sticky_error == kSuccess, label + ": sticky error left set");
        failures += check(fake().current_device == 0, label + ": device not restored");
    }

    // Allowed tp 2, a non-mapping enable failure rolls back, warns with the pair and error, and
    // restores the device.
    {
        reset_fake(0);
        fake().enable_status = {kSuccess, kUnexpected};
        PeerAccessResult result;
        bool threw = false;
        try {
            result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        } catch (const std::exception&) {
            threw = true;
        }
        failures += check(!threw, "enable failure: threw");
        failures += check_fields(result, false, false, false, 0, "enable failure");
        failures += check_warning(result, {"devices 0 and 1", "cudaErrorInjectedFailure",
                                           "injected unexpected failure"},
                                  "enable failure");
        failures += check(!fake().enabled[0][1] && !fake().enabled[1][0],
                          "enable failure: enabled direction not rolled back");
        failures += check(fake().has_call("disable_peer_access:0->1"),
                          "enable failure: rollback disable missing");
        failures += check(fake().current_device == 0,
                          "enable failure: device not restored");
    }

    // tp 1 and malformed pairs: no driver call, default result, empty warning.
    {
        reset_fake(0);
        const PeerAccessResult tp1 = apply_peer_access_policy(1, 0, 1, true, ops, statuses);
        failures += check_default_inactive(tp1, "tp 1 allow");
        failures += check(fake().calls.empty(), "tp 1 allow: driver calls recorded");

        reset_fake(0);
        const PeerAccessResult tp1_disabled =
            apply_peer_access_policy(1, 0, 1, false, ops, statuses);
        failures += check_default_inactive(tp1_disabled, "tp 1 disable");
        failures += check(fake().calls.empty(), "tp 1 disable: driver calls recorded");

        reset_fake(0);
        const PeerAccessResult duplicate = apply_peer_access_policy(2, 0, 0, true, ops, statuses);
        failures += check_default_inactive(duplicate, "duplicate device");
        failures += check(fake().calls.empty(), "duplicate device: driver calls recorded");

        reset_fake(0);
        const PeerAccessResult duplicate_disabled =
            apply_peer_access_policy(2, 0, 0, false, ops, statuses);
        failures += check_default_inactive(duplicate_disabled, "duplicate device disabled");
        failures += check(fake().calls.empty(), "duplicate device disabled: driver calls recorded");

        reset_fake(0);
        const PeerAccessResult negative = apply_peer_access_policy(2, -1, 1, true, ops, statuses);
        failures += check_default_inactive(negative, "negative device");
        failures += check(fake().calls.empty(), "negative device: driver calls recorded");

        reset_fake(0);
        const PeerAccessResult negative_disabled =
            apply_peer_access_policy(2, 0, -1, false, ops, statuses);
        failures += check_default_inactive(negative_disabled, "negative device disabled");
        failures += check(fake().calls.empty(), "negative device disabled: driver calls recorded");
    }

    // Sequential policy calls in one process: Engine A allowed enables both directions, then a
    // later Engine B disabled clears both with zero probe/enable calls.
    {
        reset_fake(0);
        const PeerAccessResult enabled = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check_fields(enabled, true, false, false, 0, "sequential enable");
        failures += check(fake().enabled[0][1] && fake().enabled[1][0],
                          "sequential enable: directions not enabled");
        fake().calls.clear();
        const PeerAccessResult disabled = apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        failures += check_fields(disabled, false, true, false, 0, "sequential disable");
        failures += check(disabled.warning.empty(), "sequential disable: warning not empty");
        failures += check(!fake().has_call("can_access_peer") &&
                              !fake().has_call("enable_peer"),
                          "sequential disable: probe or enable called");
        failures += check(!fake().enabled[0][1] && !fake().enabled[1][0],
                          "sequential disable: directions still enabled");
        failures += check(fake().current_device == 0,
                          "sequential disable: device not restored");
    }

    std::cout << (failures != 0 ? "FAIL" : "OK") << " peer_access_policy\n";
    return failures != 0 ? 1 : 0;
}
