// The tp 2 peer-access policy (ops/common/peer_access_policy.h), host only with fake driver ops.
// The decision logic is CUDA-free; the fakes record every callback in order, model per-direction
// enablement and the sticky last error, and inject driver statuses.

#include "ops/common/peer_access_policy.h"

#include <array>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using ninfer::ops::PeerAccessResult;
using ninfer::ops::detail::PeerAccessOps;
using ninfer::ops::detail::PeerAccessStatuses;
using ninfer::ops::detail::apply_peer_access_policy;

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

int fake_enable_peer_access(int peer) {
    FakeDriver& f   = fake();
    const int from  = f.current_device;
    f.calls.push_back("enable_peer_access:" + std::to_string(from) + "->" + std::to_string(peer));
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
                         fake_enable_peer_access,
                         fake_disable_peer_access,
                         fake_clear_last_error,
                         fake_error_name,
                         fake_error_string};
}

PeerAccessStatuses make_statuses() {
    return PeerAccessStatuses{kSuccess,     kAlreadyEnabled,   kNotEnabled,
                              kMapFailed,   kMemoryAllocation, kTooManyPeers};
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
    const PeerAccessOps ops         = make_ops();
    const PeerAccessStatuses statuses = make_statuses();
    int failures                    = 0;

    // Disabled tp 2, clean disable: no probe and no enable; save device, synchronize both devices,
    // disable both directions, restore the previous device.
    {
        reset_fake(0);
        const PeerAccessResult result =
            apply_peer_access_policy(2, 0, 1, false, ops, statuses);
        failures += check(!result.active, "disabled clean: active");
        failures += check(result.disabled_by_configuration, "disabled clean: disabled_by_configuration");
        failures += check(!result.mapping_failed, "disabled clean: mapping_failed");
        failures += check(result.failure_status == 0, "disabled clean: failure_status");
        failures += check(result.warning.empty(), "disabled clean: warning");
        failures += check(!fake().has_call("can_access_peer"), "disabled clean: probe called");
        failures += check(!fake().has_call("enable_peer_access"), "disabled clean: enable called");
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
        failures += check(!result.active, "disabled not_enabled: active");
        failures += check(result.disabled_by_configuration, "disabled not_enabled: disabled");
        failures += check(result.warning.empty(), "disabled not_enabled: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "disabled not_enabled: clear_last_error calls");
        failures += check(fake().sticky_error == kSuccess,
                          "disabled not_enabled: sticky error left set");
        failures += check(fake().current_device == 0,
                          "disabled not_enabled: device not restored");
    }

    // Allowed tp 2, both directions supported: probe both, enable both, restore the device.
    {
        reset_fake(0);
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check(result.active, "allowed success: active");
        failures += check(!result.disabled_by_configuration, "allowed success: disabled flag");
        failures += check(!result.mapping_failed, "allowed success: mapping_failed");
        failures += check(result.warning.empty(), "allowed success: warning");
        failures += check(fake().enabled[0][1] && fake().enabled[1][0],
                          "allowed success: directions not enabled");
        failures += check_calls({"get_device",
                                 "can_access_peer:0->1",
                                 "can_access_peer:1->0",
                                 "set_device:0",
                                 "enable_peer_access:0->1",
                                 "set_device:1",
                                 "enable_peer_access:1->0",
                                 "set_device:0"},
                                "allowed success");
        failures += check(fake().current_device == 0, "allowed success: device not restored");
    }

    // Allowed tp 2, already enabled with a matching sticky clear: active with no warning.
    {
        reset_fake(0);
        fake().enable_status = {kAlreadyEnabled, kAlreadyEnabled};
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check(result.active, "already enabled: active");
        failures += check(result.warning.empty(), "already enabled: warning not empty");
        failures += check(fake().count_call("clear_last_error") == 2,
                          "already enabled: clear_last_error calls");
        failures += check(fake().current_device == 0, "already enabled: device not restored");
    }

    // Allowed tp 2, unexpected clear return after AlreadyEnabled: warning accumulates, active stays
    // true, and an injected restore failure also contributes a warning.
    {
        reset_fake(0);
        fake().enable_status  = {kAlreadyEnabled, kAlreadyEnabled};
        fake().clear_override = kUnexpected;
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check(result.active, "already enabled clear failure: active");
        failures += check(!result.warning.empty(),
                          "already enabled clear failure: warning empty");
        failures += check(result.warning.find("cudaErrorInjectedFailure") != std::string::npos,
                          "already enabled clear failure: warning lacks error name");
        failures += check(fake().current_device == 0,
                          "already enabled clear failure: device not restored");
    }
    {
        reset_fake(0);
        fake().current_device           = 2;
        fake().set_device_status[2]     = kUnexpected;
        const PeerAccessResult result = apply_peer_access_policy(2, 0, 1, true, ops, statuses);
        failures += check(result.active, "allowed restore failure: active");
        failures += check(fake().enabled[0][1] && fake().enabled[1][0],
                          "allowed restore failure: directions not enabled");
        failures += check(!result.warning.empty(), "allowed restore failure: warning empty");
        failures += check(result.warning.find("device 2") != std::string::npos &&
                              result.warning.find("cudaErrorInjectedFailure") != std::string::npos,
                          "allowed restore failure: warning lacks device or error");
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
    }

    std::cout << (failures != 0 ? "FAIL" : "OK") << " peer_access_policy\n";
    return failures != 0 ? 1 : 0;
}
