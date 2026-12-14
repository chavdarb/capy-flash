#pragma once

// Implements: include/ninfer/ops/scaled_residual_add.h
// Match: contiguous BF16 x/update [D,T] with column-contiguous features (element (d,t) at
// t*D + d) and contiguous BF16 gamma [D]. The scalar grid-stride route covers the complete
// registered domain. The contract's two observable roundings are exactly the two
// __float2bfloat16_rn calls below, with FP32 arithmetic between them: the BF16xBF16 product
// is exact in FP32 before its first round, and the FP32 sum of two BF16 values rounds to BF16
// identically whether taken through FP32 or directly from FP64.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void scaled_residual_add_kernel(const __nv_bfloat16* gamma, __nv_bfloat16* x,
                                           const __nv_bfloat16* update, std::int64_t n,
                                           std::int64_t d_extent) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        // Linear index i walks (d,t) columns first; gamma broadcasts over t.
        const std::int64_t d = i % d_extent;
        // First rounding: bf16_rne(f32(gamma[d]) * f32(update[d,t])).
        const __nv_bfloat16 product =
            __float2bfloat16_rn(__bfloat162float(gamma[d]) * __bfloat162float(update[i]));
        // Second rounding: bf16_rne(f32(x[d,t]) + f32(product)).
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(product));
    }
}

} // namespace ninfer::ops
