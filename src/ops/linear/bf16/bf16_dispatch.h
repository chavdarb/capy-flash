#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/bf16/bf16_launch.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

// True when the finite registry names this exact [N,K] problem (the tuned A16 route).
[[nodiscard]] bool bf16_shape_registered(std::int32_t n, std::int32_t k);

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream);

// The fused-bias form on the generic route: out = BF16(FP32 accumulator + bias[row]). A registered
// (tuned) problem throws: only the generic route carries the bias operand, and dropping it would be
// a different function.
void bf16_bias_dispatch(const Tensor& x, const Weight& weight, const Tensor& bias, Tensor& out,
                        cudaStream_t stream);

} // namespace ninfer::ops::detail
