#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Op: LayerScale residual update with a pinned double-rounded chain. For every d in [0,D),
 * t in [0,T):
 *
 *   ideal[d,t] = bf16_rne( f32(x[d,t]) + f32( bf16_rne( f32(gamma[d]) * f32(update[d,t]) ) ) )
 *
 * The product is rounded to BF16 once, and the sum is then rounded once. The two rounding
 * seams are observable semantics, not private arithmetic: the fused single-round FP32 chain
 * x + gamma*update produces different BF16 bits and is not this Op (the Inkling 2 golden chain
 * is pinned per tools/inkling2_vision/README.md answer (b) — `residual + lambda * update`
 * rounds its own product, then its own sum). The independent FP64 oracle evaluates exactly
 * this double-rounded chain from the values represented by the BF16 inputs, and the updated
 * BF16 x is promoted and compared with it exactly; there is no tolerance because every
 * rounding point of the formula is specified.
 *
 * x is contiguous BF16 [D,T] updated in place. gamma is contiguous BF16 [D], broadcast over
 * the columns of x. update is contiguous BF16 [D,T] and must not overlap x; gamma must not
 * overlap x either. D and T are unbounded nonnegative extents representable by the views; a
 * zero-extent call is a legal no-op.
 *
 * Effects: every element of x is written; gamma and update are unchanged. The Op uses no
 * workspace and has no persistent state.
 */
void scaled_residual_add(const Tensor& gamma, Tensor& x, const Tensor& update, cudaStream_t stream);

} // namespace ninfer::ops
