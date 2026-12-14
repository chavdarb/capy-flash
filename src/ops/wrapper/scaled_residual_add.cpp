// ninfer::ops - scaled_residual_add wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
// See docs/op-development.md §2.
#include "ninfer/ops/scaled_residual_add.h"

#include "ops/common/validate.h"              // detail::overlaps
#include "ops/launcher/scaled_residual_add.h" // detail::scaled_residual_add_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("scaled_residual_add: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { return 0; }
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("scaled_residual_add: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

} // namespace

void scaled_residual_add(const Tensor& gamma, Tensor& x, const Tensor& update,
                         cudaStream_t stream) {
    if (gamma.dtype != DType::BF16 || x.dtype != DType::BF16 || update.dtype != DType::BF16) {
        throw std::invalid_argument("scaled_residual_add: gamma/x/update must be BF16");
    }
    // x/update are the two-dimensional [D,T] domain; gamma is the [D] column vector.
    if (x.ne[2] != 1 || x.ne[3] != 1 || update.ne[2] != 1 || update.ne[3] != 1) {
        throw std::invalid_argument("scaled_residual_add: x/update must have shape [D,T]");
    }
    if (gamma.ne[1] != 1 || gamma.ne[2] != 1 || gamma.ne[3] != 1) {
        throw std::invalid_argument("scaled_residual_add: gamma must have shape [D]");
    }
    for (int d = 0; d < 2; ++d) {
        if (update.ne[d] != x.ne[d]) {
            throw std::invalid_argument("scaled_residual_add: update/x shapes must match");
        }
    }
    if (gamma.ne[0] != x.ne[0]) {
        throw std::invalid_argument("scaled_residual_add: gamma rows must match the D of x");
    }
    if (numel_allow_zero(x, "x") == 0 || numel_allow_zero(gamma, "gamma") == 0 ||
        numel_allow_zero(update, "update") == 0) {
        return;
    }
    if (!gamma.is_contiguous() || !x.is_contiguous() || !update.is_contiguous()) {
        throw std::invalid_argument("scaled_residual_add: gamma/x/update must be contiguous");
    }
    if (gamma.data == nullptr || x.data == nullptr || update.data == nullptr) {
        throw std::invalid_argument("scaled_residual_add: gamma/x/update data must be non-null");
    }
    if (detail::overlaps(update, x) || detail::overlaps(gamma, x)) {
        throw std::invalid_argument("scaled_residual_add: update and gamma must not overlap x");
    }

    detail::scaled_residual_add_launch(gamma, x, update, stream); // single route -> direct dispatch
}

} // namespace ninfer::ops
