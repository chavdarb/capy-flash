#include "ninfer/ops/softmax_attention.h"

#include "ops/softmax_attention/dense/packed/launch.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeads = 16;

// Registered profiles of packed_softmax_attention (softmax_attention.h).
constexpr std::int32_t kQwenVisionHeadDim    = 72;
constexpr float kQwenVisionExpectedScale     = 0.11785113019775792073f; // 1/sqrt(72)
constexpr std::int32_t kInklingVisionHeadDim = 64;
constexpr float kInklingVisionExpectedScale  = 0.125F; // 1/sqrt(64), exact

// Returns the head dimension selected by the registered profile.
std::int32_t require_profile(AttentionHeadGeometry geometry, float scale, const char* op) {
    if (!valid_attention_head_geometry(geometry) || geometry.query_heads != kHeads ||
        geometry.kv_heads != kHeads) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
    if (geometry.head_dim == kQwenVisionHeadDim) {
        if (!std::isfinite(scale) || std::abs(scale - kQwenVisionExpectedScale) > 1.0e-7f) {
            throw std::invalid_argument(std::string(op) + ": D=72 scale must be 1/sqrt(72)");
        }
        return kQwenVisionHeadDim;
    }
    if (geometry.head_dim == kInklingVisionHeadDim) {
        if (!std::isfinite(scale) || std::abs(scale - kInklingVisionExpectedScale) > 1.0e-7f) {
            throw std::invalid_argument(std::string(op) + ": D=64 scale must be 1/sqrt(64)");
        }
        return kInklingVisionHeadDim;
    }
    throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
}

void require_qkv(const Tensor& tensor, std::int32_t head_dim, std::int32_t tokens, const char* op,
                 const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != head_dim || tensor.ne[1] != kHeads ||
        tensor.ne[2] != tokens || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " shape");
    }
    constexpr std::int64_t elem = 2;
    if (tensor.nb[0] != elem || tensor.nb[1] != elem * head_dim ||
        tensor.nb[2] < elem * head_dim * kHeads || (tensor.nb[2] % elem) != 0) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " strides");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

std::int32_t validate_qkv(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                          AttentionHeadGeometry geometry, float scale, const char* op) {
    const std::int32_t head_dim = require_profile(geometry, scale, op);
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_qkv(q, head_dim, tokens, op, "q");
    require_qkv(k, head_dim, tokens, op, "k");
    require_qkv(v, head_dim, tokens, op, "v");
    require_qkv(out, head_dim, tokens, op, "out");
    if (!out.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": out must be contiguous");
    }
    return tokens;
}

} // namespace

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens =
        validate_qkv(q, k, v, out, geometry, scale, "packed_softmax_attention");
    if (segment_length <= 0 || tokens % segment_length != 0) {
        throw std::invalid_argument("packed_softmax_attention: invalid uniform segment length");
    }
    if (geometry.head_dim == kInklingVisionHeadDim) {
        // Dispatch point for the Inkling 2 Mini vision profile (softmax_attention.h). The packed
        // flash kernel is built for D=72: ops/softmax_attention/dense/packed/kernel.cuh fixes
        // kPackedAttentionHeadDim=72, kPackedAttentionPaddedD=128 and the ceil(72/16) QK
        // fragment count, and the launcher grid fixes kPackedAttentionHeads, so
        // detail::packed_attention_uniform_launch cannot express D=64. The implementation step
        // adds a D=64 route (plan D4: a vision_kernel<64,8>-style specialization); until then the
        // validated D=64 profile must throw here rather than launch a wrong-geometry kernel.
        throw std::invalid_argument("packed_softmax_attention: D=64 kernel pending");
    }
    detail::packed_attention_uniform_launch(q, k, v, segment_length, out, stream);
}

} // namespace ninfer::ops
