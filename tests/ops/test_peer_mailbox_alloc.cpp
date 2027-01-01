// PeerMailbox constructor cleanup under an injected cudaMalloc failure, and the device-mapping
// check under a fabricated cudaPointerGetAttributes result (src/ops/common/peer_mailbox.cu). A
// throwing constructor runs no destructor, so its catch(...) must release() the partial
// allocations itself. cudaFree is wrapped too, to count the releases exactly rather than infer
// them from cudaMemGetInfo's coarse free bytes. Link-time wrappers reach only this executable;
// the production path has no fault hooks. While inactive they delegate, so ExecutionContext setup
// and the recovery constructions stay real.
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/peer_mailbox.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// Test-only fault configuration and allocation trace, reset between cases.
struct AllocFaults {
    bool active        = false;
    int fail_call      = 0; // 1-based cudaMalloc call to fail; 0: none
    int malloc_calls   = 0;
    int live           = 0;     // successful real cudaMalloc minus cudaFree while active
    bool mapping_fault = false; // cudaPointerGetAttributes reports the inbox unmapped
};

AllocFaults faults;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

extern "C" {
cudaError_t CUDARTAPI __real_cudaMalloc(void**, std::size_t);
cudaError_t CUDARTAPI __real_cudaFree(void*);
cudaError_t CUDARTAPI __real_cudaPointerGetAttributes(cudaPointerAttributes*, const void*);

cudaError_t CUDARTAPI __wrap_cudaMalloc(void** pointer, std::size_t bytes) {
    if (!faults.active) { return __real_cudaMalloc(pointer, bytes); }
    ++faults.malloc_calls;
    if (faults.malloc_calls == faults.fail_call) {
        *pointer = nullptr;
        return cudaErrorMemoryAllocation;
    }
    const cudaError_t status = __real_cudaMalloc(pointer, bytes);
    if (status == cudaSuccess) { ++faults.live; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFree(void* pointer) {
    const cudaError_t status = __real_cudaFree(pointer);
    if (faults.active && status == cudaSuccess && pointer != nullptr) { --faults.live; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaPointerGetAttributes(cudaPointerAttributes* attributes,
                                                      const void* pointer) {
    if (!faults.active || !faults.mapping_fault) {
        return __real_cudaPointerGetAttributes(attributes, pointer);
    }
    *attributes               = cudaPointerAttributes{};
    attributes->type          = cudaMemoryTypeHost; // the peer inbox is not mapped device memory
    attributes->device        = 0;
    attributes->devicePointer = nullptr;
    return cudaSuccess;
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::cout << "skip: peer mailbox allocation needs two CUDA devices\n";
        return 77;
    }
    const ninfer::ExecutionContext ec({0, 1});
    const bool peer_access = ninfer::ops::enable_peer_access(ec);

    int failures = 0;

    // 1. Host storage: rank 1's epoch cudaMalloc fails after rank 0's succeeded. The ctor throws
    //    runtime_error and release() frees the one partial allocation; a normal mailbox still
    //    constructs afterwards.
    {
        faults           = AllocFaults{};
        faults.active    = true;
        faults.fail_call = 2;
        bool threw       = false;
        std::string message;
        try {
            ninfer::ops::PeerMailbox mailbox(ec, 256, 2, 0, ninfer::ops::MailboxStorage::Host);
        } catch (const std::runtime_error& e) {
            threw   = true;
            message = e.what();
        }
        const auto trace = faults;
        faults           = AllocFaults{};
        failures += check(threw, "host alloc: the failed cudaMalloc did not throw runtime_error");
        failures += check(message.find("cudaMalloc") != std::string::npos,
                          "host alloc: the throw was not the cudaMalloc failure");
        failures += check(trace.malloc_calls == 2, "host alloc: both ranks were not attempted");
        failures += check(trace.live == 0, "host alloc: the partial allocation was not released");
        ninfer::ops::PeerMailbox recovered(ec, 256, 2, 0, ninfer::ops::MailboxStorage::Host);
        failures += check(recovered.storage() == ninfer::ops::MailboxStorage::Host &&
                              !recovered.hang_reported(),
                          "host alloc: a normal mailbox no longer constructs after the failure");
    }

    if (peer_access) {
        // 2. Device storage: rank 1's inbox cudaMalloc fails after rank 0's larger inbox
        //    succeeded; release() must free that partial inbox.
        {
            faults           = AllocFaults{};
            faults.active    = true;
            faults.fail_call = 2;
            bool threw       = false;
            std::string message;
            try {
                ninfer::ops::PeerMailbox mailbox(ec, 24576, 2, 0,
                                                 ninfer::ops::MailboxStorage::Device);
            } catch (const std::runtime_error& e) {
                threw   = true;
                message = e.what();
            }
            const auto trace = faults;
            faults           = AllocFaults{};
            failures +=
                check(threw, "device alloc: the failed cudaMalloc did not throw runtime_error");
            failures += check(message.find("cudaMalloc") != std::string::npos,
                              "device alloc: the throw was not the cudaMalloc failure");
            failures +=
                check(trace.malloc_calls == 2, "device alloc: both ranks were not attempted");
            failures += check(trace.live == 0, "device alloc: the partial inbox was not released");
            ninfer::ops::PeerMailbox recovered(ec, 24576, 2, 0,
                                               ninfer::ops::MailboxStorage::Device);
            failures += check(recovered.storage() == ninfer::ops::MailboxStorage::Device &&
                                  !recovered.hang_reported(),
                              "device alloc: a normal mailbox no longer constructs after the "
                              "failure");
        }

        // 3. Device storage: the mapping check rejects an inbox reported as unmapped host memory.
        //    Both inboxes allocated, so release() must free both.
        {
            faults               = AllocFaults{};
            faults.active        = true;
            faults.mapping_fault = true;
            bool threw           = false;
            std::string message;
            try {
                ninfer::ops::PeerMailbox mailbox(ec, 24576, 2, 0,
                                                 ninfer::ops::MailboxStorage::Device);
            } catch (const std::runtime_error& e) {
                threw   = true;
                message = e.what();
            }
            const auto trace = faults;
            faults           = AllocFaults{};
            failures += check(threw, "mapping: the unmapped inbox did not throw runtime_error");
            failures += check(message.find("not mapped") != std::string::npos,
                              "mapping: the throw was not the mapping check");
            failures += check(trace.malloc_calls == 2, "mapping: both inboxes were not allocated");
            failures += check(trace.live == 0, "mapping: the allocated inboxes were not released");
            ninfer::ops::PeerMailbox recovered(ec, 24576, 2, 0,
                                               ninfer::ops::MailboxStorage::Device);
            failures += check(recovered.storage() == ninfer::ops::MailboxStorage::Device &&
                                  !recovered.hang_reported(),
                              "mapping: a normal mailbox no longer constructs after the failure");
        }
    } else {
        std::cout << "skip: device-mailbox cases require bidirectional peer access\n";
    }

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " peer mailbox allocation cleanup\n";
    return failures == 0 ? 0 : 1;
}
