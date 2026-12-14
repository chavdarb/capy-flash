#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>
#include <vector>

namespace ninfer::ops {

/**
 * Applies RoPE in place. Every mode except Vision axial 2-D is split-half NeoX: for pair
 * i in [0,rotary_dim/2), angle phi(i,t), and each head:
 *
 *   ideal[i]              = x[i] * cos(phi) - x[i+R/2] * sin(phi)
 *   ideal[i+rotary_dim/2] = x[i+R/2] * cos(phi) + x[i] * sin(phi).
 *
 * Dimensions [rotary_dim,head_dim) are unchanged. Supported modes are:
 *
 * - Text 1-D: positions I32 [T], either head_dim=256 with even 0<rotary_dim<=256, or the
 *   DFlash full-head domain head_dim=rotary_dim=128; phi=positions[t]*theta^(-2*i/rotary_dim).
 * - Text MRoPE: positions I32 [T,3], head_dim=256, rotary_dim=64; pair i uses axis i%3 with
 *   the same frequency as Text 1-D.
 * - Vision 2-D: positions I32 [T,2], head_dim=rotary_dim=72; pairs 0..17 use axis 0 and pairs
 *   18..35 use axis 1, each with local frequency theta^(-2*(i%18)/36).
 * - Vision axial 2-D (Inkling 2 Mini): positions I32 [T,2] with positions[t]=(row,col), the
 *   coordinate order of the Inkling 2 golden rope tables (CLS row (0,0), patches 1-indexed);
 *   head_dim=rotary_dim=64, and all 64 dimensions rotate with no unchanged tail. Pairing is
 *   adjacent interleaved pairs (2j,2j+1), j in [0,32) — not the split-half geometry of the
 *   modes above:
 *
 *     out[2j]   = x[2j]*cos(phi_j) - x[2j+1]*sin(phi_j)
 *     out[2j+1] = x[2j+1]*cos(phi_j) + x[2j]*sin(phi_j)
 *     phi_j     = float(positions[axis(j),t]) * bf16(theta^(-2*(j%16)/32)),
 *
 *   with axis(j)=1 (the width coordinate) for j in [0,16) and axis(j)=0 (the height coordinate)
 *   for j in [16,32), because the oracle composes cat([freq_w,freq_h]).repeat_interleave(2) over
 *   an (N,2)=(row,col) position table and rotates each interleaved channel pair (oracle
 *   Inkling2VisionRotaryEmbedding.recomposition_frequencies and
 *   rotate_pairwise/apply_rotary_pos_emb_vision, native_source modeling_inkling2.py:927-930 and
 *   :933-949). The frequency is the oracle's BF16-rounded inverse-frequency buffer: the golden's
 *   Inkling2VisionRotaryEmbedding carries inv_freq as a non-persistent buffer, the BF16 model load
 *   rounds it, and the rope forward widens the rounded values back to FP32 (measured: the rounded
 *   table reproduces the committed cos/sin to 6e-8; the exact FP32 table is up to 1.3e-3 away and
 *   alone keeps the layer-0 attention stage above its gate). Angles are FP32 products with FP32
 *   sin/cos, and each rotated value receives exactly one BF16 round (the oracle's single
 *   FP32->BF16 cast). Position (0,0) makes every angle zero, so the CLS row passes through as a
 *   bit-exact identity handled by positions, not by a kernel special case.
 *
 * With a YaRN table installed on the device (rope_install_text_yarn below) for this rotary_dim and
 * theta, both Text modes take phi(i,t) = positions[axis(i),t] * inv_freq[i] (the FP32 product)
 * from the table, with the same axes, and multiply cos(phi) and sin(phi) by its attention factor.
 *
 * positions is contiguous I32 storage in axis-major order: positions[axis*tokens + token] for the
 * 2-D and 3-D modes (the [T,2]/[T,3] shape labels the extents; the shipped Vision2D kernel and
 * every 2-D/3-D caller index it that way), positions[token] for 1-D. theta is positive and finite.
 * Q/K tensors are BF16 [head_dim,heads,T] with positive head counts, contiguous head features and
 * heads, and an optional padded token stride. The registered optimized domains are D256/R64 Text
 * Q/K head geometries 24/4 and 16/2, D128/R128 1-D Text geometry 32/8, plus Vision geometry 16/16,
 * and Vision axial 2-D geometry 16/16. The axial 2-D kernel is general in the head counts and
 * launches one CTA per token (src/ops/kernel/rope.cuh). q and k must not overlap one another or
 * positions. The Op mutates only dimensions [0,rotary_dim) of the supplied Q/K tensor storage.
 * The oracle evaluates the rotated dimensions naively in FP64 from the represented inputs. The
 * updated BF16 values are promoted and compared directly with that result; output storage rounding
 * belongs to the Op's numerical criterion, not the oracle. Unrotated dimensions remain bit-exact.
 * Private kernel arithmetic is implementation-defined. The Op uses no workspace; its only
 * persistent state is the YaRN table.
 */
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
          cudaStream_t stream);

// Single-tensor form with the same formula and storage contract. The head count comes directly
// from x; Q versus K role does not change the transformation.
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& x, cudaStream_t stream);

/**
 * YaRN for Text RoPE, as Hugging Face rope_type "yarn": with factor > 1, computes the inverse
 * frequencies and the attention factor of rotary_dim 64 (ops/kernel/yarn.h) and puts them in the
 * constant memory of each of `devices`. From then on every Text RoPE of this rotary_dim and theta
 * takes them: rope above, rmsnorm_rope_text_shard and the QSA indexer (sparse_attention.h); such
 * a launch on a device not in `devices` throws. factor <= 1 removes the table: every route is the
 * plain RoPE again, bit for bit. One table per process, set before the launches that use it.
 */
void rope_install_text_yarn(const std::vector<int>& devices, float factor,
                            std::uint32_t original_max_position, int rotary_dim, float theta);

} // namespace ninfer::ops
