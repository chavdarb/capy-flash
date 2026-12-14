#pragma once

// The Inkling 2 content fingerprint of one image item: SHA-256 over the canonical BF16 patch bytes
// the tower reads plus the item's grid and prompt placeholder span. The family keeps its own copy
// of the hash primitive (qwen3_5/frontend/digest.h is the sibling implementation); the two families
// do not share code.
//
// The digest is retained by VisionItem after its host payload is released, so a resident prefix
// and a later prompt can compare the image content without keeping the payload.

#include "models/inkling2/frontend/processor.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::models::inkling2::frontend {

using Sha256Digest = std::array<std::uint8_t, 32>;

[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> input);
[[nodiscard]] Sha256Digest sha256(std::string_view input);
[[nodiscard]] std::string sha256_hex(const Sha256Digest& digest);

// The canonical content identity of one prepared image: a fixed 32-byte header (version, grid,
// placeholder span, patch-element count) followed by the patch values serialized as little-endian
// 16-bit BF16 bit patterns - the same bytes PreparedMediaPayload uploads to the tower on the
// supported little-endian hosts. Host addresses and pointer values are never hashed.
[[nodiscard]] Sha256Digest vision_content_digest(std::span<const std::uint16_t> bf16_patches,
                                                 const VisionGrid& grid, std::uint32_t token_begin,
                                                 std::uint32_t token_count);

} // namespace ninfer::models::inkling2::frontend
