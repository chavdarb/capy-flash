#pragma once

// Test drivers below the Engine construct their own ExecutionContext. A --require-p2p case runs
// the production peer-access policy before loading the model; the ordinary cases keep the default
// host-staged fact. Returns 77 when the pair cannot establish direct peer access, and throws on
// unexpected driver failures so a broken policy does not masquerade as a skipped test.

#include "core/device.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace ninfer::test {

inline int require_direct_peer_access(ExecutionContext& execution) {
    const ops::PeerAccessResult result = ops::apply_peer_access(execution, true);
    if (result.disabled_by_configuration) {
        throw std::logic_error("requiring peer access selected the configured-disable policy");
    }
    if (!result.warning.empty()) {
        throw std::runtime_error("requiring peer access failed: " + result.warning);
    }
    const cudaError_t pending = cudaGetLastError();
    if (pending != cudaSuccess) {
        throw std::runtime_error(std::string("requiring peer access left CUDA error ") +
                                 cudaGetErrorName(pending) + ": " + cudaGetErrorString(pending));
    }
    if (!result.active) {
        std::cout << "SKIP: direct peer access unavailable ("
                  << (result.mapping_failed ? "peer mapping failed" : "driver denied peer access")
                  << ")\n";
        return 77;
    }
    if (!execution.peer_access || execution.tp != 2) {
        throw std::logic_error("active peer access was not published on the tp 2 ExecutionContext");
    }
    return 0;
}

} // namespace ninfer::test
