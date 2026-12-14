#include "models/inkling2/frontend/digest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::models::inkling2::frontend {
namespace {

constexpr std::array<std::uint32_t, 64> kRound{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};

std::uint32_t load_be32(const std::uint8_t* bytes) {
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U) | static_cast<std::uint32_t>(bytes[3]);
}

void store_be32(std::uint32_t value, std::uint8_t* bytes) {
    bytes[0] = static_cast<std::uint8_t>(value >> 24U);
    bytes[1] = static_cast<std::uint8_t>(value >> 16U);
    bytes[2] = static_cast<std::uint8_t>(value >> 8U);
    bytes[3] = static_cast<std::uint8_t>(value);
}

void process_block(std::array<std::uint32_t, 8>& state, const std::uint8_t* block) {
    std::array<std::uint32_t, 64> words{};
    for (std::size_t i = 0; i < 16; ++i) { words[i] = load_be32(block + 4 * i); }
    for (std::size_t i = 16; i < words.size(); ++i) {
        const std::uint32_t s0 =
            std::rotr(words[i - 15], 7) ^ std::rotr(words[i - 15], 18) ^ (words[i - 15] >> 3U);
        const std::uint32_t s1 =
            std::rotr(words[i - 2], 17) ^ std::rotr(words[i - 2], 19) ^ (words[i - 2] >> 10U);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    std::uint32_t a = state[0];
    std::uint32_t b = state[1];
    std::uint32_t c = state[2];
    std::uint32_t d = state[3];
    std::uint32_t e = state[4];
    std::uint32_t f = state[5];
    std::uint32_t g = state[6];
    std::uint32_t h = state[7];
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::uint32_t sum1     = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const std::uint32_t choose   = (e & f) ^ (~e & g);
        const std::uint32_t t1       = h + sum1 + choose + kRound[i] + words[i];
        const std::uint32_t sum0     = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2       = sum0 + majority;
        h                            = g;
        g                            = f;
        f                            = e;
        e                            = d + t1;
        d                            = c;
        c                            = b;
        b                            = a;
        a                            = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

// One 32-bit field of the content header, little-endian.
void store_le32(std::uint32_t value, std::uint8_t* bytes) {
    bytes[0] = static_cast<std::uint8_t>(value);
    bytes[1] = static_cast<std::uint8_t>(value >> 8U);
    bytes[2] = static_cast<std::uint8_t>(value >> 16U);
    bytes[3] = static_cast<std::uint8_t>(value >> 24U);
}

void store_le64(std::uint64_t value, std::uint8_t* bytes) {
    for (std::uint32_t byte = 0; byte < 8; ++byte) {
        bytes[byte] = static_cast<std::uint8_t>(value >> (8U * byte));
    }
}

constexpr std::uint32_t kVisionDigestVersion   = 1;
constexpr std::size_t kVisionDigestHeaderBytes = 32;
constexpr std::size_t kPatchSerializationChunk = 4096;

// Incremental SHA-256, so a patch payload is fingerprinted without a second copy of its bytes.
class Sha256Context {
public:
    void update(std::span<const std::uint8_t> input) {
        if (input.size() > std::numeric_limits<std::uint64_t>::max() / 8ULL - total_) {
            throw std::overflow_error("payload is too large to fingerprint");
        }
        total_ += input.size();
        if (buffered_ != 0) {
            const std::size_t take = std::min(input.size(), buffer_.size() - buffered_);
            for (std::size_t i = 0; i < take; ++i) { buffer_[buffered_ + i] = input[i]; }
            buffered_ += take;
            input = input.subspan(take);
            if (buffered_ == buffer_.size()) {
                process_block(state_, buffer_.data());
                buffered_ = 0;
            }
        }
        while (input.size() >= buffer_.size()) {
            process_block(state_, input.data());
            input = input.subspan(buffer_.size());
        }
        if (!input.empty()) {
            if (input.size() >= buffer_.size()) {
                throw std::logic_error("SHA-256 tail update exceeds one block");
            }
            for (std::size_t i = 0; i < input.size(); ++i) { buffer_[i] = input[i]; }
            buffered_ = input.size();
        }
    }

    [[nodiscard]] Sha256Digest finish() {
        // 0x80, zeros to byte 56 of the final block(s), then the 64-bit big-endian bit count.
        buffer_[buffered_++] = 0x80U;
        if (buffered_ > 56) {
            std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffered_), buffer_.end(), 0);
            process_block(state_, buffer_.data());
            std::fill(buffer_.begin(), buffer_.end(), 0);
        } else {
            std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffered_), buffer_.end(), 0);
        }
        const std::uint64_t bits = total_ * 8ULL;
        for (std::size_t i = 0; i < 8; ++i) {
            buffer_[buffer_.size() - 1U - i] = static_cast<std::uint8_t>(bits >> (8U * i));
        }
        process_block(state_, buffer_.data());
        Sha256Digest digest{};
        for (std::size_t i = 0; i < state_.size(); ++i) {
            store_be32(state_[i], digest.data() + 4 * i);
        }
        return digest;
    }

private:
    std::array<std::uint32_t, 8> state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffered_ = 0;
    std::uint64_t total_  = 0;
};

} // namespace

Sha256Digest sha256(std::span<const std::uint8_t> input) {
    Sha256Context context;
    context.update(input);
    return context.finish();
}

Sha256Digest sha256(std::string_view input) {
    return sha256(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(input.data()),
                                                input.size()));
}

std::string sha256_hex(const Sha256Digest& digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result(digest.size() * 2, '\0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
        result[2 * i]     = hex[digest[i] >> 4U];
        result[2 * i + 1] = hex[digest[i] & 0x0fU];
    }
    return result;
}

Sha256Digest vision_content_digest(std::span<const std::uint16_t> bf16_patches,
                                   const VisionGrid& grid, std::uint32_t token_begin,
                                   std::uint32_t token_count) {
    std::array<std::uint8_t, kVisionDigestHeaderBytes> header{};
    store_le32(kVisionDigestVersion, header.data());
    store_le32(grid.temporal, header.data() + 4);
    store_le32(grid.height, header.data() + 8);
    store_le32(grid.width, header.data() + 12);
    store_le32(token_begin, header.data() + 16);
    store_le32(token_count, header.data() + 20);
    store_le64(static_cast<std::uint64_t>(bf16_patches.size()), header.data() + 24);

    Sha256Context context;
    context.update(header);
    std::array<std::uint8_t, kPatchSerializationChunk> bytes{};
    std::size_t used = 0;
    for (const std::uint16_t value : bf16_patches) {
        bytes[used++] = static_cast<std::uint8_t>(value);
        bytes[used++] = static_cast<std::uint8_t>(value >> 8U);
        if (used == bytes.size()) {
            context.update(bytes);
            used = 0;
        }
    }
    if (used != 0) { context.update(std::span<const std::uint8_t>(bytes).first(used)); }
    return context.finish();
}

} // namespace ninfer::models::inkling2::frontend
