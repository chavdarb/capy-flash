#pragma once

// ninfer::ops::detail - private launch prototype for scaled_residual_add. Included by the
// wrapper (host) and defined by the launcher (.cu). Not part of the public api.
// See docs/op-development.md §2.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Host entry; assumes inputs already validated by the wrapper.
void scaled_residual_add_launch(const Tensor& gamma, Tensor& x, const Tensor& update,
                                cudaStream_t stream);

} // namespace ninfer::ops::detail
