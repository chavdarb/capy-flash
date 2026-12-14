#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: scatter
 *
 * Math / indexing:
 *   destination[:, indices[i]] = source[:, source_row_offset + i] for 0 <= i < V.
 *
 * Logical shapes:
 *   BF16 source [D,S], I32 indices [V], BF16 destination [D,T], all contiguous.
 *   source_row_offset >= 0 and source_row_offset + V <= S. The offset selects the copied row
 *   range inside a wider source (a prefill handoff holding an image item's merged rows, of which
 *   one chunk splices a contiguous run); the default 0 is the whole-source form.
 *
 * Numeric:
 *   Exact BF16 element copies. Callers provide indices in [0,T) with no duplicates when
 *   deterministic overwrite order is required.
 *
 * Effects:
 *   Overwrites only the selected destination columns; all other columns retain their old values.
 *   Inputs and destination must not alias.
 *
 * Workspace:
 *   None. The Op has no persistent state side effect beyond the selected destination writes.
 *
 * Supported routes:
 *   D divisible by eight with 16-byte-aligned source/destination uses BF16x8 copies; other aligned
 *   even D uses BF16x2; remaining contiguous dimensions use scalar copies.
 */
void scatter(const Tensor& src, const Tensor& indices, Tensor& dst, cudaStream_t stream,
             std::int32_t source_row_offset = 0);

/**
 * Scatter compact request-major BF16 blocks into lane-owned fixed storage.
 *
 * source is contiguous [D,W,B], lanes and valid_columns are contiguous I32 [B], and destination
 * is a possibly row-sliced [D,W',C] view with dense rows and explicit column/lane strides, W' >= W
 * (a lane may hold more columns than one round writes). C is lane capacity, independent of B; a
 * feature slice retains its parent storage strides.
 * For each b and j<valid_columns[b]:
 *
 *   destination[:,j,lanes[b]] = source[:,j,b]
 *
 * Columns j>=valid_columns[b], every unselected lane and rows outside the destination slice
 * remain unchanged. The caller supplies distinct lanes in [0,C), valid_columns in [0,W], and
 * strides describing disjoint columns/lanes. D is divisible by eight and all column starts are
 * 16-byte aligned. Inputs and destination do not alias. There is no workspace; device zero
 * counts leave the corresponding lane unchanged without reading source values.
 */
void scatter_bf16_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                        Tensor& destination, cudaStream_t stream);

} // namespace ninfer::ops
