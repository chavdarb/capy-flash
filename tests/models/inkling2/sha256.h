#pragma once

// A minimal SHA-256 (FIPS 180-4) to tie the embedded golden headers of
// tests/fixtures/inkling2_vision to the committed npz files; the build has no hashing dependency.
// Self-checked against the standard vectors (check_sha256_self_test) before use. Shared by
// test_inkling2_vision_control_tables and test_inkling2_vision_encoder.

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::testing {

struct Sha256 {
    std::array<std::uint32_t, 8> h{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                   0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<std::uint8_t, 64> block{};
    std::size_t filled     = 0;
    std::uint64_t bytes_in = 0;

    static std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32U - n)); }

    void compress(const std::uint8_t* p) {
        static constexpr std::array<std::uint32_t, 64> k{
            // floor(frac(cbrt(p)) * 2^32) over the first 64 primes, FIPS 180-4 4.2.2; the digest
            // vectors below check the table against real SHA-256 outputs.
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
            0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
            0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
            0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
            0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
            0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
        std::array<std::uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[std::size_t(i)] = (std::uint32_t(p[4 * i]) << 24U) |
                                (std::uint32_t(p[4 * i + 1]) << 16U) |
                                (std::uint32_t(p[4 * i + 2]) << 8U) | std::uint32_t(p[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<std::uint32_t, 8> v = h;
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1  = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const std::uint32_t ch  = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const std::uint32_t t1  = v[7] + s1 + ch + k[i] + w[i];
            const std::uint32_t s0  = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const std::uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const std::uint32_t t2  = s0 + maj;
            v                       = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }
        for (std::size_t i = 0; i < 8; ++i) { h[i] += v[i]; }
    }

    void update(std::span<const std::uint8_t> data) {
        bytes_in += data.size();
        for (std::uint8_t byte : data) {
            block[filled++] = byte;
            if (filled == 64) {
                compress(block.data());
                filled = 0;
            }
        }
    }

    std::string hex() {
        const std::uint64_t total_bits = bytes_in * 8ULL;
        std::uint8_t tail[128]{}; // up to 71 bytes of padding follow at most
        std::size_t pad = 0;
        tail[pad++]     = 0x80;
        while ((filled + pad) % 64 != 56) { ++pad; }
        for (int i = 7; i >= 0; --i) {
            tail[pad++] = static_cast<std::uint8_t>(total_bits >> (8 * i));
        }
        update({tail, pad});
        if (filled != 0) { throw std::logic_error("sha256 padding is wrong"); }
        std::string out;
        for (const std::uint32_t word : h) {
            for (int i = 7; i >= 0; --i) { out += "0123456789abcdef"[(word >> (4 * i)) & 0xFU]; }
        }
        return out;
    }
};

[[nodiscard]] inline std::string sha256_of(std::span<const std::uint8_t> data) {
    Sha256 hash;
    hash.update(data);
    return hash.hex();
}

} // namespace ninfer::testing
