#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

std::int32_t packed_attention_uniform_tile(std::int32_t segment_length);

// head_dim selects the registered profile: 72 (D=72, padded to 128) or 64 (D=64, padded to 64).
void packed_attention_uniform_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                     std::int32_t head_dim, std::int32_t segment_length,
                                     Tensor& out, cudaStream_t stream);

void packed_attention_uniform_launch_with_tile(const Tensor& q, const Tensor& k, const Tensor& v,
                                               std::int32_t head_dim, std::int32_t segment_length,
                                               std::int32_t tile_size, Tensor& out,
                                               cudaStream_t stream);

} // namespace ninfer::ops::detail
