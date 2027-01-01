// The enable_peer_access decision and rollback logic (src/ops/common/allreduce.cu) under injected
// CUDA peer-access failures. The pair needs two real devices but NO P2P hardware: link-time
// wrappers around cudaDeviceCanAccessPeer / cudaDeviceEnablePeerAccess /
// cudaDeviceDisablePeerAccess report the configured results, so the selection, the
// symmetric-support guard and the #41 rollback run exactly as in production. The wrappers affect
// only this test executable; the production path has no fault hooks.
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <iostream>

namespace {

int g_pair[2] = {0, 1};

// Test-only fault configuration and call trace, reset between cases.
struct PeerFaults {
    bool active           = false;
    int can_access[2]     = {1, 1};                     // per direction, rank 0's direction first
    cudaError_t enable[2] = {cudaSuccess, cudaSuccess}; // per rank
    cudaError_t disable   = cudaSuccess;                // every rollback disable
    int enable_calls[2]   = {0, 0};
    int disable_calls[2]  = {0, 0};
};

PeerFaults faults;

// Every wrapped call names the peer device: rank 0's direction targets g_pair[1].
int rank_of_peer(int peer) { return peer == g_pair[1] ? 0 : 1; }

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

// While injecting, the wrappers report the configured result WITHOUT calling the real runtime:
// the pair may have no P2P at all (GeForce), and a real enable would leave device state the later
// cases do not expect. When not injecting they delegate, so ExecutionContext setup stays real.
extern "C" {
cudaError_t CUDARTAPI __real_cudaDeviceCanAccessPeer(int*, int, int);
cudaError_t CUDARTAPI __real_cudaDeviceEnablePeerAccess(int, unsigned int);
cudaError_t CUDARTAPI __real_cudaDeviceDisablePeerAccess(int);

cudaError_t CUDARTAPI __wrap_cudaDeviceCanAccessPeer(int* can_access, int device, int peer) {
    if (!faults.active) { return __real_cudaDeviceCanAccessPeer(can_access, device, peer); }
    *can_access = faults.can_access[rank_of_peer(peer)];
    return cudaSuccess;
}

cudaError_t CUDARTAPI __wrap_cudaDeviceEnablePeerAccess(int peer, unsigned int flags) {
    if (!faults.active) { return __real_cudaDeviceEnablePeerAccess(peer, flags); }
    const int rank = rank_of_peer(peer);
    ++faults.enable_calls[rank];
    return faults.enable[rank];
}

cudaError_t CUDARTAPI __wrap_cudaDeviceDisablePeerAccess(int peer) {
    if (!faults.active) { return __real_cudaDeviceDisablePeerAccess(peer); }
    const int rank = rank_of_peer(peer);
    ++faults.disable_calls[rank];
    return faults.disable;
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::cout << "skip: peer enable needs two CUDA devices\n";
        return 77;
    }
    const ninfer::ExecutionContext ec({0, 1});
    g_pair[0] = ec.dev[0]->device;
    g_pair[1] = ec.dev[1]->device;

    int failures = 0;

    // 1. Both directions supported and both enables succeed: direct P2P is reported active.
    faults        = PeerFaults{};
    faults.active = true;
    failures += check(ninfer::ops::enable_peer_access(ec), "normal: P2P not reported active");
    failures += check(faults.enable_calls[0] == 1 && faults.enable_calls[1] == 1,
                      "normal: both directions were not enabled exactly once");
    failures += check(faults.disable_calls[0] == 0 && faults.disable_calls[1] == 0,
                      "normal: a rollback ran although both enables succeeded");

    // 2. The driver denies peer access in both directions: staged fallback, no enable attempted.
    faults               = PeerFaults{};
    faults.active        = true;
    faults.can_access[0] = 0;
    faults.can_access[1] = 0;
    failures += check(!ninfer::ops::enable_peer_access(ec), "offpeer: denial was not reported");
    failures += check(faults.enable_calls[0] == 0 && faults.enable_calls[1] == 0,
                      "offpeer: an enable was attempted although the driver denied peer access");

    // 3. Asymmetric support is not a usable transport for a symmetric collective.
    faults               = PeerFaults{};
    faults.active        = true;
    faults.can_access[1] = 0;
    failures +=
        check(!ninfer::ops::enable_peer_access(ec), "asymmetric: one-sided support was accepted");
    failures += check(faults.enable_calls[0] == 0 && faults.enable_calls[1] == 0,
                      "asymmetric: an enable was attempted on one-sided support");

    // 4. #41: the second enable fails after the first succeeded; the direction enabled here must
    //    be undone and the staged path reported instead of aborting startup.
    faults           = PeerFaults{};
    faults.active    = true;
    faults.enable[1] = cudaErrorMapBufferObjectFailed;
    failures += check(!ninfer::ops::enable_peer_access(ec),
                      "partial: the failed enable was not reported as a fallback");
    failures += check(faults.enable_calls[0] == 1 && faults.enable_calls[1] == 1,
                      "partial: both enables were not attempted");
    failures += check(faults.disable_calls[0] == 1 && faults.disable_calls[1] == 0,
                      "partial: the rollback did not disable exactly the direction enabled here");

    // 5. The rollback's disable also fails: still a fallback, no exception escapes, and no sticky
    //    CUDA error is left for an unrelated launcher.
    faults           = PeerFaults{};
    faults.active    = true;
    faults.enable[1] = cudaErrorMapBufferObjectFailed;
    faults.disable   = cudaErrorInvalidDevice;
    bool returned    = false;
    bool threw       = false;
    try {
        returned = ninfer::ops::enable_peer_access(ec);
    } catch (...) { threw = true; }
    failures +=
        check(!threw, "disable-failure: an exception escaped the tolerated rollback failure");
    failures += check(!returned, "disable-failure: the failed undo was not reported as a fallback");
    failures += check(faults.disable_calls[0] == 1,
                      "disable-failure: the enabled direction was not undone");
    failures += check(cudaGetLastError() == cudaSuccess,
                      "disable-failure: a sticky CUDA error was left behind");

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " peer enable decision and rollback\n";
    return failures == 0 ? 0 : 1;
}
