// Implements: include/ninfer/ops/scaled_residual_add.h
// Finite dispatch: one scalar grid-stride route over the full contiguous domain validated by
// the wrapper. FP32 math with the contract's two explicit BF16 rounds (ops/kernel/
// scaled_residual_add.cuh); no packed variant is registered yet.
#include "ops/launcher/scaled_residual_add.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/scaled_residual_add.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void scaled_residual_add_launch(const Tensor& gamma, Tensor& x, const Tensor& update,
                                cudaStream_t stream) {
    const std::int64_t n   = x.numel();
    constexpr int kBlock   = 256;
    constexpr int kMaxGrid = 4096;
    const int grid         = static_cast<int>(std::min<std::int64_t>(
        kMaxGrid, std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock)))));
    scaled_residual_add_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gamma.data), static_cast<__nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(update.data), n, static_cast<std::int64_t>(x.ne[0]));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
