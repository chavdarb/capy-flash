// The policy-aware peer-access entry point against the real CUDA runtime and driver.
//
// Runs only on a pair of devices that reports capability in both directions; every other
// environment prints SKIP and exits 77. The sequence allow=true -> allow=false -> allow=true
// checks the effective fact on the ExecutionContext and leaves no sticky CUDA error behind.

#include "core/device.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <exception>
#include <iostream>
#include <string>

using ninfer::ExecutionContext;
namespace ops = ninfer::ops;

namespace {

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

int main() {
    int device_count            = 0;
    const cudaError_t count_out = cudaGetDeviceCount(&device_count);
    if (count_out != cudaSuccess || device_count < 2) {
        std::cout << "SKIP: fewer than two CUDA devices\n";
        return 77;
    }
    (void)cudaGetLastError();

    int forward          = 0;
    int reverse          = 0;
    const cudaError_t fw = cudaDeviceCanAccessPeer(&forward, 0, 1);
    const cudaError_t rv = cudaDeviceCanAccessPeer(&reverse, 1, 0);
    (void)cudaGetLastError();
    if (fw != cudaSuccess || rv != cudaSuccess || forward == 0 || reverse == 0) {
        std::cout << "SKIP: peer access capability unavailable\n";
        return 77;
    }

    int failures = 0;
    try {
        ExecutionContext ec({0, 1});
        const ops::PeerAccessResult allowed = ops::apply_peer_access(ec, true);
        failures += check(allowed.active, "allow=true: active");
        failures += check(ec.peer_access, "allow=true: ec.peer_access");
        failures += check(!allowed.disabled_by_configuration,
                          "allow=true: disabled_by_configuration");
        failures += check(cudaGetLastError() == cudaSuccess, "allow=true: sticky error");

        const ops::PeerAccessResult disabled = ops::apply_peer_access(ec, false);
        failures += check(!disabled.active, "allow=false: active");
        failures += check(disabled.disabled_by_configuration,
                          "allow=false: disabled_by_configuration");
        failures += check(!disabled.mapping_failed, "allow=false: mapping_failed");
        failures += check(disabled.warning.empty(), "allow=false: warning: " + disabled.warning);
        failures += check(!ec.peer_access, "allow=false: ec.peer_access");
        failures += check(cudaGetLastError() == cudaSuccess, "allow=false: sticky error");

        const ops::PeerAccessResult reenabled = ops::apply_peer_access(ec, true);
        failures += check(reenabled.active, "allow=true again: active");
        failures += check(ec.peer_access, "allow=true again: ec.peer_access");
        failures += check(cudaGetLastError() == cudaSuccess, "allow=true again: sticky error");

        const ops::PeerAccessResult cleanup = ops::apply_peer_access(ec, false);
        failures += check(!cleanup.active && cleanup.disabled_by_configuration,
                          "cleanup disable");
        failures += check(cudaGetLastError() == cudaSuccess, "cleanup disable: sticky error");
    } catch (const std::exception& error) {
        std::cout << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }

    std::cout << (failures != 0 ? "FAIL" : "OK") << " peer_access_policy_cuda\n";
    return failures != 0 ? 1 : 0;
}
