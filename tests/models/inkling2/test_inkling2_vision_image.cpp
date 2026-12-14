// Inkling 2 Vision host image path (M5: src/models/inkling2/frontend/image.*, CPU only).
//
// 1. Format detection: PNG, JPEG and WebP magic bytes pass the gate; every other leading
//    bytes, empty input, a WebP prefix that stops inside the chunk fourcc (12, 14 and 15 bytes:
//    there is no fourcc to read, and the gate must not look past the buffer), and an unknown WebP
//    chunk are refused by name before decoding, and corrupt media passes through to the house
//    decoder's wrapped refusal.
// 2. Decode to payload, bit-exact: the committed PNG fixtures decode to the M0 golden source bytes,
//    and `prepare_image()` over them reproduces the oracle's `pixel_values` FP32 bits and their
//    BF16 round exactly, as `check_pixels` of
//    tests/models/inkling2/test_inkling2_vision_control_tables.cpp pins for the raw arrays. That
//    covers the tile-aligned 40 x 40 image (one tile) and the odd 61 x 129 image (a 2 x 4 tile grid
//    with padded bottom row and right column). The FP32 goldens are read from the embedded copies
//    in tests/fixtures/inkling2_vision/inkling2_vision_golden.h, whose tie to the committed npz
//    bytes that test verifies by SHA-256.
// 3. Lossless WebP of the same image must decode sample-for-sample equal to the PNG; a
//    grayscale PNG must decode to the duplicated-luma RGB of the oracle's grayscale_to_rgb, pinned
//    by the SHA-256 of the whole decoded buffer (not only by r == g == b); JPEG is smoke-qualified
//    only (dimensions, grid, finiteness) because lossy decoding differs by design and no golden
//    pins it.
// 4. The per-item cap (D7, reject never downscale): refused one tile past 4096 merged tokens,
//    accepted at exactly 4096, in both the wide and the tall direction, and a caller-lowered
//    ceiling is honoured.
// 5. Video (D6) is refused by construction - the t > 1 handoff error path (`patch_row_count`) is
//    pinned by name, and an animated WebP passes the format gate and is refused by the decoder as
//    containing no frame.
// 6. The stored processor_config.json cross-check: the released bytes are accepted; every
//    deviation the compiled pipeline cannot run is refused by a named message, including a missing
//    required member and a scalar where three values are required.
//
// Fixture provenance (tests/fixtures/inkling2/images/; 4908 B img_small.png, 1708 B
// img_small_gray.png, 3860 B img_small.jpg, 4912 B img_small.webp, 23736 B img_odd.png, 648 B
// img_animated.webp). One-liners, run in the repo root with the pinned oracle interpreter (Pillow
// 13.0.0 / numpy 2.5.4, the M0 manifest build); they regenerate the committed bytes bit for bit
// (verified by SHA-256). PNG and lossless WebP were round-trip checked sample-exact against the
// golden array at creation, JPEG differs by design:
//
//   /data/venvs/inkvision/bin/python -c "import numpy as np; from PIL import Image; \
//     d = 'tests/fixtures/inkling2/images/'; \
//     a = np.load('tests/fixtures/inkling2_vision/img_small_image.npz')['image0']; \
//     Image.fromarray(a, 'RGB').save(d + 'img_small.png'); \
//     Image.fromarray(a, 'RGB').convert('L').save(d + 'img_small_gray.png'); \
//     Image.fromarray(a, 'RGB').save(d + 'img_small.webp', format='WEBP', lossless=True, \
//       quality=100, method=6); \
//     Image.fromarray(a, 'RGB').save(d + 'img_small.jpg', format='JPEG', quality=92, \
//       subsampling=0)"
//
//   /data/venvs/inkvision/bin/python -c "import numpy as np; from PIL import Image; \
//     a = np.load('tests/fixtures/inkling2_vision/img_odd_image.npz')['image0']; \
//     Image.fromarray(a, 'RGB').save('tests/fixtures/inkling2/images/img_odd.png')"
//
// The animated WebP is two 8 x 8 lossless frames cut from the img_small golden array - the plain
// crop and its vertical flip - in a VP8X container with ANIM and two ANMF chunks, which FFmpeg 6.1
// does not read at all. Run in the repo root with the same interpreter:
//
//   /data/venvs/inkvision/bin/python -c "import numpy as np; from PIL import Image; \
//     a = np.load('tests/fixtures/inkling2_vision/img_small_image.npz')['image0'][:8, :8]; \
//     Image.fromarray(a, 'RGB').save('tests/fixtures/inkling2/images/img_animated.webp', \
//       format='WEBP', save_all=True, append_images=[Image.fromarray(a[::-1], 'RGB')], \
//       duration=100, loop=0, lossless=True, quality=100, method=6)"

#include "fixtures/inkling2_vision/inkling2_vision_golden.h"
#include "models/inkling2/config.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/load/processor_config.h"
#include "models/inkling2/sha256.h"

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::testing::inkling2_vision;
using ninfer::testing::sha256_of;
namespace frontend = ninfer::models::inkling2::frontend;
namespace loading  = ninfer::models::inkling2::loading;
using ninfer::models::inkling2::VisionConfig;
using Json = nlohmann::json;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

void require(bool condition, const std::string& message) {
    if (!condition) { fail(message); }
}

VisionConfig tower_config() {
    return VisionConfig{
        .depth               = 23,
        .hidden_size         = 1024,
        .num_heads           = 16,
        .mlp_ratio           = 4,
        .layer_norm_eps      = 1e-5F,
        .patch_size          = 20,
        .merge_size          = 2,
        .posemb_grid_size    = 32,
        .temporal_patch_size = 2,
        .projection_hidden   = 4096,
        .text_hidden_size    = 2304,
    };
}

// The M7 cap wiring: the house decode under the registered 4096-merged-token ceiling, whose
// acquisition Policy the cap-derived decoder pixel bound bounds (frontend/image.h).
frontend::DecodedImage decode_capped(std::span<const std::uint8_t> bytes) {
    return frontend::decode_image(tower_config(), bytes, frontend::kMaximumVisionItemMergedTokens);
}

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { fail("cannot open the committed fixture " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::vector<std::uint8_t> fixture(const std::string& name) {
    return read_file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/inkling2/images/" + name);
}

// ------------------------------------------------------------ golden bit decoding (as M3 test)

std::vector<std::uint8_t> hex_bytes(std::string_view hex) {
    const auto nibble = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9') { return static_cast<std::uint8_t>(c - '0'); }
        if (c >= 'a' && c <= 'f') { return static_cast<std::uint8_t>(c - 'a' + 10); }
        throw std::logic_error("golden hex string holds a non-digit");
    };
    if (hex.size() % 2 != 0) { throw std::logic_error("golden hex string has odd length"); }
    std::vector<std::uint8_t> bytes(hex.size() / 2);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(nibble(hex[2 * i]) * 16 + nibble(hex[2 * i + 1]));
    }
    return bytes;
}

std::vector<std::uint32_t> golden_f32_bits(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::uint32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<std::uint16_t> golden_u16(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<std::int32_t> golden_i32(std::string_view hex) {
    const std::vector<std::uint8_t> bytes = hex_bytes(hex);
    std::vector<std::int32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::uint32_t bits_of(float value) {
    return static_cast<std::uint32_t>(std::bit_cast<std::uint32_t>(value));
}

// ---------------------------------------------------------------- sha-256

// The shared SHA-256 of these tests (tests/models/inkling2/sha256.h, the same one the
// control-tables test uses to tie the golden header to the committed npz files). Here it pins the
// whole decoded buffer of the grayscale fixture.
const std::vector<std::uint8_t> kAbc{'a', 'b', 'c'};

void check_sha256_self_test() {
    if (sha256_of({}) != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ||
        sha256_of(kAbc) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        fail("the SHA-256 implementation fails its standard vectors");
    }
}

// ---------------------------------------------------------------- fixtures of the golden header

const GoldenPixels& pixels(std::string_view name) {
    for (int i = 0; i < kPixelCount; ++i) {
        if (std::string_view(kPixels[i].name) == name) { return kPixels[i]; }
    }
    fail("the golden header no longer carries " + std::string(name));
}

const GoldenPixels& small_pixels() { return pixels("img_small"); }

const GoldenPixels& odd_pixels() { return pixels("img_odd"); }

// The bit-exact payload check of the M3 test, over an image decoded from container bytes: for every
// tile of the golden `image_grid_thw` and every sub-patch row of its merge block, the payload row
// (tile, my, mx) at (y, x, c) is the golden tile-form value (tile, my * patch + y,
// mx * patch + x, c) - golden.py's [tiles, tile, tile, 3] layout.
void check_payload_bits_against_golden(const frontend::PreparedPatches& patches,
                                       const GoldenPixels& golden, std::string_view label) {
    const std::uint32_t patch            = tower_config().patch_size;
    const std::uint32_t merge            = tower_config().merge_size;
    const std::uint32_t tile             = frontend::tile_size(tower_config());
    const std::vector<std::int32_t> grid = golden_i32(golden.grid);
    if (patches.grid.temporal != std::uint32_t(grid[0]) ||
        patches.grid.height != std::uint32_t(grid[1]) ||
        patches.grid.width != std::uint32_t(grid[2]) || patches.features != 1200 ||
        patches.values.size() != std::size_t(golden.patches) * 1200) {
        fail(std::string(label) + ": the prepared grid or payload size is not the oracle's");
    }
    const std::vector<std::uint32_t> f32_gold  = golden_f32_bits(golden.f32);
    const std::vector<std::uint16_t> bf16_gold = golden_u16(golden.bf16);
    for (std::uint32_t tile_row = 0; tile_row < patches.grid.height; ++tile_row) {
        for (std::uint32_t tile_col = 0; tile_col < patches.grid.width; ++tile_col) {
            const std::size_t tile_number = std::size_t(tile_row) * patches.grid.width + tile_col;
            for (std::uint32_t my = 0; my < merge; ++my) {
                for (std::uint32_t mx = 0; mx < merge; ++mx) {
                    const std::span<const float> values =
                        patches.row(std::uint32_t(tile_number * 4 + my * merge + mx));
                    for (std::uint32_t y = 0; y < patch; ++y) {
                        for (std::uint32_t x = 0; x < patch; ++x) {
                            for (std::uint32_t c = 0; c < 3; ++c) {
                                const std::size_t want =
                                    ((tile_number * tile + my * patch + y) * tile + mx * patch +
                                     x) *
                                        3 +
                                    c;
                                const std::size_t got = (std::size_t(y) * patch + x) * 3 + c;
                                if (bits_of(values[got]) != f32_gold[want]) {
                                    fail(std::string(label) + ": tile " +
                                         std::to_string(tile_number) + " sub (" +
                                         std::to_string(my) + "," + std::to_string(mx) +
                                         ") pixel (" + std::to_string(y) + "," + std::to_string(x) +
                                         "," + std::to_string(c) + ") differs in FP32 bits");
                                }
                                if (frontend::to_bf16(values[got]) != bf16_gold[want]) {
                                    fail(std::string(label) + ": tile " +
                                         std::to_string(tile_number) + " sub (" +
                                         std::to_string(my) + "," + std::to_string(mx) +
                                         ") pixel (" + std::to_string(y) + "," + std::to_string(x) +
                                         "," + std::to_string(c) + ") differs in the BF16 round");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 1. format detection

void check_format_detection() {
    const std::vector<std::uint8_t> png  = fixture("img_small.png");
    const std::vector<std::uint8_t> jpg  = fixture("img_small.jpg");
    const std::vector<std::uint8_t> webp = fixture("img_small.webp");
    if (frontend::detect_image_format(png) != frontend::ImageFormat::Png) {
        fail("the PNG fixture did not detect as PNG");
    }
    if (frontend::detect_image_format(jpg) != frontend::ImageFormat::Jpeg) {
        fail("the JPEG fixture did not detect as JPEG");
    }
    if (frontend::detect_image_format(webp) != frontend::ImageFormat::WebP) {
        fail("the lossless WebP fixture did not detect as WebP");
    }
    // The other WebP container forms pass the gate on their fourcc alone.
    std::vector<std::uint8_t> vp8x = webp;
    std::memcpy(vp8x.data() + 12, "VP8X", 4);
    if (frontend::detect_image_format(vp8x) != frontend::ImageFormat::WebP) {
        fail("a VP8X fourcc did not detect as WebP");
    }
    std::vector<std::uint8_t> vp8 = webp;
    std::memcpy(vp8.data() + 12, "VP8 ", 4);
    if (frontend::detect_image_format(vp8) != frontend::ImageFormat::WebP) {
        fail("a VP8 fourcc did not detect as WebP");
    }
    std::vector<std::uint8_t> not_webp = webp;
    std::memcpy(not_webp.data() + 12, "ACML", 4);
    try {
        (void)frontend::detect_image_format(not_webp);
        fail("an unknown WebP chunk fourcc was accepted");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                "an unknown WebP fourcc refused with the wrong kind");
        require(std::string(error.what()).find("unsupported image format") != std::string::npos,
                "an unknown WebP fourcc did not refuse by name");
    }

    // A WebP container cut inside its chunk fourcc. "RIFF" + a size + "WEBP" is 12 bytes and the
    // fourcc spans 12..16, so prefixes of 12, 14 and 15 bytes carry no fourcc at all and are
    // refused by name, before the decoder is asked for a frame (a 12-byte "RIFF....WEBP" is what a
    // truncated base64 body hands the path). The planted buffer makes the boundary non-negotiable:
    // the four bytes right past each short span spell a valid "VP8X" fourcc, so a gate that read
    // four bytes regardless of the span length would accept them. 16 bytes is enough to read the
    // fourcc, and is accepted.
    const auto refuses_short_webp = [](std::span<const std::uint8_t> bytes, std::string_view what) {
        try {
            (void)frontend::detect_image_format(bytes);
            fail("a " + std::to_string(bytes.size()) + "-byte WebP prefix (" + std::string(what) +
                 ") was accepted by the format gate");
        } catch (const frontend::ImageError& error) {
            require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                    "a " + std::to_string(bytes.size()) + "-byte WebP prefix (" +
                        std::string(what) + ") refused with the wrong kind");
            require(std::string(error.what()).find("unsupported image format") != std::string::npos,
                    "a " + std::to_string(bytes.size()) + "-byte WebP prefix (" +
                        std::string(what) + ") did not refuse by name");
        }
    };
    const std::array<std::uint8_t, 20> planted{
        {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', 'X', 0, 0, 0, 0}};
    if (frontend::detect_image_format({planted.data(), 16}) != frontend::ImageFormat::WebP) {
        fail("a 16-byte WebP header was not detected as WebP");
    }
    for (const std::size_t length : {std::size_t(12), std::size_t(14), std::size_t(15)}) {
        refuses_short_webp({planted.data(), length}, "fourcc planted past the span");
        const std::vector<std::uint8_t> prefix(webp.begin(), webp.begin() + std::ptrdiff_t(length));
        require(prefix.size() == length && std::memcmp(prefix.data(), "RIFF", 4) == 0 &&
                    std::memcmp(prefix.data() + 8, "WEBP", 4) == 0,
                "the truncated WebP prefix is not the RIFF + WEBP header");
        refuses_short_webp(prefix, "prefix of the committed WebP fixture");
        try {
            (void)decode_capped(prefix);
            fail("a " + std::to_string(length) + "-byte WebP prefix reached the decoder");
        } catch (const frontend::ImageError& error) {
            require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                    "the " + std::to_string(length) +
                        "-byte WebP prefix refused with the wrong kind at decode");
            require(std::string(error.what()).find("unsupported image format") != std::string::npos,
                    "the " + std::to_string(length) +
                        "-byte WebP prefix did not refuse by name at decode");
        }
    }

    const std::map<std::string, std::vector<std::uint8_t>> foreign = {
        {"gif", {'G', 'I', 'F', '8', '9', 'a', 0, 0}},
        {"bmp", {'B', 'M', 0, 0}},
        {"tiff-le", {'I', 'I', 42, 0}},
        {"ico", {0, 0, 1, 0}},
        {"text", {'h', 'e', 'l', 'l', 'o'}},
    };
    for (const auto& [name, bytes] : foreign) {
        try {
            (void)frontend::detect_image_format(bytes);
            fail("the " + name + " container was accepted");
        } catch (const frontend::ImageError& error) {
            require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                    "the " + name + " container refused with the wrong kind");
            require(std::string(error.what()).find("PNG, JPEG and WebP") != std::string::npos,
                    "the " + name + " container did not refuse by name");
        }
    }
    try {
        (void)frontend::detect_image_format({});
        fail("empty image bytes were accepted");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                "empty bytes refused with the wrong kind");
        require(std::string(error.what()) == "image bytes are empty",
                "empty bytes did not refuse by name");
    }

    // Corrupt media passes the magic gate and the decoder's refusal arrives as a named
    // InvalidMedia: a truncated PNG and a JPEG-header soup.
    for (const std::vector<std::uint8_t> corrupt :
         {std::vector<std::uint8_t>(png.begin(), png.begin() + 40),
          std::vector<std::uint8_t>{0xff, 0xd8, 0xff, 0x00, 0x01, 0x02, 0x03}}) {
        try {
            (void)decode_capped(corrupt);
            fail("corrupt image bytes decoded");
        } catch (const frontend::ImageError& error) {
            require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                    "corrupt media refused with the wrong kind");
        }
    }
}

// ---------------------------------------------------------------- 2-3. decode to payload

void check_png_bit_exact() {
    const std::vector<std::uint8_t> bytes = fixture("img_small.png");
    const frontend::DecodedImage image    = decode_capped(bytes);
    if (image.width != 40 || image.height != 40 || image.rgb.size() != 40 * 40 * 3) {
        fail("the PNG fixture did not decode as 40 x 40 RGB8");
    }
    // The decoded samples are the golden source bytes, not just a payload that normalizes
    // to the same bits.
    const std::vector<std::uint8_t> source = hex_bytes(small_pixels().source);
    if (image.rgb != source) { fail("the PNG decode differs from the golden source bytes"); }
    check_payload_bits_against_golden(frontend::prepare_image(tower_config(), image.view()),
                                      small_pixels(), "img_small.png");
    // The whole acquisition path, cap included, lands on the same payload.
    check_payload_bits_against_golden(frontend::prepare_encoded_image(tower_config(), bytes),
                                      small_pixels(), "prepare_encoded_image(png)");
}

void check_odd_png_bit_exact() {
    // The fixture that is not tile-aligned: 61 x 129 becomes a 2 x 4 grid of 40-px tiles, 32
    // sub-patch rows, its bottom row and right column padded. The golden header carries the same
    // image's source bytes and pixel arrays (embedded by M3 from tests/fixtures/
    // inkling2_vision/img_odd_{image,pixels}.npz), so the PNG path is bit-exact against them,
    // pad included.
    const std::vector<std::uint8_t> bytes = fixture("img_odd.png");
    const frontend::DecodedImage image    = decode_capped(bytes);
    if (image.width != 129 || image.height != 61 || image.rgb.size() != 61 * 129 * 3) {
        fail("the odd-size PNG fixture did not decode as 129 x 61 RGB8");
    }
    const std::vector<std::uint8_t> source = hex_bytes(odd_pixels().source);
    if (image.rgb != source) {
        fail("the odd-size PNG decode differs from the golden source bytes");
    }
    check_payload_bits_against_golden(frontend::prepare_image(tower_config(), image.view()),
                                      odd_pixels(), "img_odd.png");
    check_payload_bits_against_golden(frontend::prepare_encoded_image(tower_config(), bytes),
                                      odd_pixels(), "prepare_encoded_image(img_odd.png)");
}

void check_webp_lossless_matches_png() {
    const std::vector<std::uint8_t> png    = fixture("img_small.png");
    const std::vector<std::uint8_t> webp   = fixture("img_small.webp");
    const frontend::DecodedImage from_png  = decode_capped(png);
    const frontend::DecodedImage from_webp = decode_capped(webp);
    if (from_webp.width != 40 || from_webp.height != 40 || from_webp.rgb.size() != 4800) {
        fail("the lossless WebP fixture did not decode as 40 x 40 RGB8");
    }
    if (from_webp.rgb != from_png.rgb) {
        fail("the lossless WebP decode differs from the PNG decode sample for sample");
    }
    check_payload_bits_against_golden(frontend::prepare_image(tower_config(), from_webp.view()),
                                      small_pixels(), "img_small.webp");
}

void check_grayscale_duplication() {
    // do_convert_rgb for a grayscale source: the oracle's `tvF.grayscale_to_rgb`
    // (image_processing_backends.py) and PIL's `convert("RGB")` both repeat the luma three
    // times, and the decoder's sws gray->RGB24 does the same, so the three channels must be
    // bit-equal to the stored luma. This is the do_convert_rgb case on which the house
    // decoder, the oracle and PIL agree bit for bit; CMYK is not pinned by any golden
    // (header note).
    //
    // The hashes below are recomputed from the committed fixture in the oracle venv
    // (/data/venvs/inkvision/bin/python, Pillow 13.0.0):
    //
    //   a = np.asarray(Image.open('tests/fixtures/inkling2/images/img_small_gray.png'))   # mode L
    //   hashlib.sha256(a.tobytes()).hexdigest()                                 # the stored luma
    //   hashlib.sha256(np.ascontiguousarray(np.repeat(a[..., None], 3, 2)).tobytes()).hexdigest()
    //
    // They pin the whole decoded buffer, not only the r == g == b relation: the first says the
    // decoder's gray->RGB24 kept the stored 8-bit luma unchanged in the red channel, the second
    // says the buffer is exactly that luma repeated three times, row-major and unpadded.
    constexpr std::string_view kStoredLumaSha256 =
        "bd5cc2a2483c29b284e34f4e66fd7b02586ccba42f890c4d5926ab5524ad80e6";
    constexpr std::string_view kExpectedRgb24Sha256 =
        "df6063cfc5f6c6b40059bc29726b281ee16cdb27ce5c7ede25f736caa27648ec";
    const std::vector<std::uint8_t> bytes = fixture("img_small_gray.png");
    const frontend::DecodedImage image    = decode_capped(bytes);
    if (image.width != 40 || image.height != 40 || image.rgb.size() != 4800) {
        fail("the grayscale PNG fixture did not decode as 40 x 40 RGB8");
    }
    for (std::size_t i = 0; i < 1600; ++i) {
        const std::uint8_t luma = image.rgb[3 * i];
        if (image.rgb[3 * i + 1] != luma || image.rgb[3 * i + 2] != luma) {
            fail("grayscale to RGB did not duplicate the luma channel");
        }
    }
    std::vector<std::uint8_t> luma;
    luma.reserve(1600);
    for (std::size_t i = 0; i < 1600; ++i) { luma.push_back(image.rgb[3 * i]); }
    if (sha256_of(luma) != kStoredLumaSha256) {
        fail("the grayscale decode is not the stored luma of the fixture: got " +
             sha256_of(std::span<const std::uint8_t>(luma)));
    }
    if (sha256_of(image.rgb) != kExpectedRgb24Sha256) {
        fail("the grayscale decode buffer is not the luma repeated three times: got " +
             sha256_of(image.rgb));
    }
    const frontend::PreparedPatches patches = frontend::prepare_image(tower_config(), image.view());
    for (const float value : patches.values) {
        if (!std::isfinite(value)) { fail("the grayscale payload is not finite"); }
    }
}

void check_jpeg_smoke() {
    // Lossy by design: no golden pins JPEG bits. Smoke-qualified means it decodes at the
    // fixture's dimensions and produces a fully finite payload inside the normalized range.
    const std::vector<std::uint8_t> bytes = fixture("img_small.jpg");
    const frontend::DecodedImage image    = decode_capped(bytes);
    if (image.width != 40 || image.height != 40 || image.rgb.size() != 4800) {
        fail("the JPEG fixture did not decode as 40 x 40 RGB8");
    }
    const frontend::PreparedPatches patches = frontend::prepare_image(tower_config(), image.view());
    if (patches.grid.temporal != 1 || patches.grid.height != 1 || patches.grid.width != 1 ||
        patches.values.size() != std::size_t(small_pixels().patches) * 1200) {
        fail("the JPEG payload grid is not the oracle's for a 40 x 40 image");
    }
    for (const float value : patches.values) {
        if (!std::isfinite(value) || value < -1.0078432F || value > 1.0F) {
            fail("the JPEG payload left the normalized range");
        }
    }
}

// ---------------------------------------------------------------- 4. the per-item cap

std::vector<std::uint8_t> solid_strip(std::uint64_t width, std::uint8_t level) {
    return std::vector<std::uint8_t>(std::size_t(width) * 1 * 3, level);
}

std::vector<std::uint8_t> solid_column(std::uint64_t height, std::uint8_t level) {
    return std::vector<std::uint8_t>(std::size_t(height) * 1 * 3, level);
}

void check_caps() {
    const std::uint64_t tile = frontend::tile_size(tower_config());
    require(frontend::kMaximumVisionItemMergedTokens == 4096,
            "the per-item Vision ceiling moved off 4096");

    // Exactly 4096 tiles (163840 px wide, one px tall): accepted, P_sub = 4 * 4096 rows,
    // every value the solid level normalized.
    const std::vector<std::uint8_t> at_cap = solid_strip(4096 * tile, 7);
    const frontend::RgbImage image_at_cap{
        .width  = static_cast<std::uint32_t>(4096 * tile),
        .height = 1,
        .rgb    = at_cap,
    };
    const frontend::PreparedPatches patches =
        frontend::prepare_image_item(tower_config(), image_at_cap);
    if (patches.grid.height != 1 || patches.grid.width != 4096 ||
        patches.values.size() != std::size_t(4) * 4096 * 1200) {
        fail("the 4096-tile image did not prepare the registered P_sub extent");
    }
    // A one-pixel-tall strip: the first 60 values of every row (y = 0, the tile's first 20 px)
    // are the solid level, and everything below row 0 is the -1 pad.
    const float want = frontend::normalize_pixel(7);
    const float pad  = frontend::normalize_pixel(frontend::kPadLevel);
    if (patches.values.front() != want || patches.values[59] != want || patches.values[60] != pad ||
        patches.values.back() != pad) {
        fail("the 4096-tile payload does not carry the solid level over the source row and the "
             "-1 pad below it");
    }

    // One tile past the ceiling: refused by name, with the BudgetExceeded kind.
    const std::vector<std::uint8_t> over = solid_strip(4096 * tile + 1, 7);
    const frontend::RgbImage image_over{
        .width  = static_cast<std::uint32_t>(4096 * tile + 1),
        .height = 1,
        .rgb    = over,
    };
    try {
        (void)frontend::prepare_image_item(tower_config(), image_over);
        fail("a 4097-tile image was accepted");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::BudgetExceeded,
                "the 4097-tile image refused with the wrong kind");
        require(std::string(error.what()).find("4096 merged tokens") != std::string::npos,
                "the cap refusal did not name the ceiling");
        require(std::string(error.what()).find("not downscaled") != std::string::npos,
                "the cap refusal did not state the D7 policy");
    }

    // The transposed strips, the same extents with the roles of height and width swapped:
    // image_grid() takes the tile rows from the height, so a 1 px wide, 163840 px tall image is the
    // same 4096 tiles and must be accepted, and 163841 px tall must be refused.
    const std::vector<std::uint8_t> tall_at_cap = solid_column(4096 * tile, 7);
    const frontend::RgbImage image_tall{
        .width  = 1,
        .height = static_cast<std::uint32_t>(4096 * tile),
        .rgb    = tall_at_cap,
    };
    const frontend::PreparedPatches tall = frontend::prepare_image_item(tower_config(), image_tall);
    if (tall.grid.height != 4096 || tall.grid.width != 1 ||
        tall.values.size() != std::size_t(4) * 4096 * 1200) {
        fail("the 4096-tile column did not prepare the registered P_sub extent");
    }
    // Every tile's first column is the source, the remaining 19 columns of every sub-patch are the
    // -1 pad: within a row of 1200 values the first three (x = 0, c = 0..2) are the solid level.
    if (tall.values.front() != want || tall.values[2] != want || tall.values[3] != pad ||
        tall.values.back() != pad) {
        fail("the 4096-tile column does not carry the solid level over its first pixel column and "
             "the -1 pad over the rest");
    }
    const std::vector<std::uint8_t> tall_over = solid_column(4096 * tile + 1, 7);
    const frontend::RgbImage image_tall_over{
        .width  = 1,
        .height = static_cast<std::uint32_t>(4096 * tile + 1),
        .rgb    = tall_over,
    };
    try {
        (void)frontend::prepare_image_item(tower_config(), image_tall_over);
        fail("a 4097-tile column was accepted");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::BudgetExceeded,
                "the 4097-tile column refused with the wrong kind");
        require(std::string(error.what()).find("4096 merged tokens") != std::string::npos,
                "the transposed cap refusal did not name the ceiling");
    }

    // A caller-lowered ceiling (the future --max-vision-tokens wiring) is honoured below the
    // model cap; zero is refused; the 40 x 40 fixture fits any ceiling of one tile or more.
    try {
        (void)frontend::prepare_image_item(tower_config(), image_at_cap, 4095);
        fail("a lowered ceiling of 4095 accepted 4096 tiles");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::BudgetExceeded,
                "the lowered ceiling refused with the wrong kind");
    }
    try {
        (void)frontend::image_grid_within_cap(tower_config(), 40, 40, 0);
        fail("a zero ceiling was accepted");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::BudgetExceeded,
                "the zero ceiling refused with the wrong kind");
    }
    const std::vector<std::uint8_t> png = fixture("img_small.png");
    if (frontend::prepare_image_item(tower_config(), decode_capped(png).view(), 1).grid.width !=
        1) {
        fail("the 40 x 40 fixture did not fit a ceiling of one tile");
    }
}

// ---------------------------------------------------------------- 5. video by construction

void check_video_refusal() {
    // The acquisition path cannot build t > 1: image_grid is always one frame...
    if (frontend::image_grid(tower_config(), 40, 40).temporal != 1) {
        fail("image_grid produced a multi-frame grid");
    }
    // ...and the pinned handoff error for an image_grid_thw with t > 1 refuses by name.
    try {
        (void)frontend::patch_row_count(
            tower_config(), frontend::VisionGrid{.temporal = 2, .height = 1, .width = 1});
        fail("a two-frame grid reached the patch tables");
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()) ==
                    "vision patches come from one frame: a multi-frame grid is video",
                "the t > 1 handoff refusal moved: " + std::string(error.what()));
    }

    // The animated container of the fixture set: a VP8X WebP with ANIM and two ANMF chunks
    // (Pillow's writer, 648 B). The magic gate accepts it on its VP8X fourcc, and the decoder is
    // the one that refuses it: FFmpeg 6.1 has no animated-WebP support, it skips ANIM and ANMF,
    // logs "image data not found" on its own log and submits no frame, so the house decoder reports
    // the packet as invalid input. The pinned behavior is the ImageError kind and the house wording
    // of that refusal; the observed message in full is "failed to submit media packet: Invalid data
    // found when processing input".
    const std::vector<std::uint8_t> animated = fixture("img_animated.webp");
    if (frontend::detect_image_format(animated) != frontend::ImageFormat::WebP) {
        fail("the animated WebP fixture did not pass the format gate");
    }
    try {
        (void)decode_capped(animated);
        fail("the animated WebP fixture decoded a frame");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                "the animated WebP refused with the wrong kind");
        require(std::string(error.what()).find("failed to submit media packet") !=
                    std::string::npos,
                "the animated WebP refusal did not carry the decoder wording: " +
                    std::string(error.what()));
    }
    // The whole path refuses it the same way, before any payload is sized.
    try {
        (void)frontend::prepare_encoded_image(tower_config(), animated);
        fail("the animated WebP fixture reached the payload builder");
    } catch (const frontend::ImageError& error) {
        require(error.kind() == frontend::ImageErrorKind::InvalidMedia,
                "the animated WebP refused with the wrong kind on the whole path");
    }
}

// ---------------------------------------------------------------- 6. processor config

// The released /data/models/inkling-2-mini-vision-encoder/processor_config.json, byte contents.
constexpr std::string_view kRealProcessorConfig = R"json({
  "image_processor": {
    "do_convert_rgb": true,
    "do_normalize": true,
    "do_rescale": true,
    "image_mean": [
      0.5,
      0.5,
      0.5
    ],
    "image_processor_type": "Inkling2ImageProcessor",
    "image_std": [
      0.5,
      0.5,
      0.5
    ],
    "rescale_factor": 0.00392156862745098,
    "size": {
      "height": 40,
      "width": 40
    }
  },
  "image_token": "<|unused_200054|>",
  "processor_class": "Inkling2Processor"
})json";

void expect_reject(std::string_view json, std::string_view needle) {
    try {
        loading::check_processor_config(json, tower_config());
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find(needle) == std::string::npos) {
            fail("refusal for <" + std::string(needle) + "> said: " + std::string(error.what()));
        }
        return;
    }
    fail("processor config with <" + std::string(needle) + "> was accepted");
}

std::string variant(const std::function<void(Json&)>& edit) {
    Json config = Json::parse(kRealProcessorConfig);
    edit(config);
    return config.dump();
}

void check_processor_config() {
    loading::check_processor_config(kRealProcessorConfig, tower_config());

    expect_reject(variant([](Json& c) { c["image_processor"]["image_mean"] = {0.49, 0.5, 0.5}; }),
                  "image_mean");
    expect_reject(variant([](Json& c) { c["image_processor"]["image_std"] = {0.5, 0.51, 0.5}; }),
                  "image_std");
    expect_reject(variant([](Json& c) { c["image_processor"]["patch_size"] = 16; }),
                  "patch geometry");
    expect_reject(variant([](Json& c) { c["image_processor"]["temporal_patch_size"] = 1; }),
                  "temporal_patch_size");
    expect_reject(variant([](Json& c) { c["image_processor"]["merge_size"] = 3; }), "merge_size");
    // A hidden member: the engine reads every member it accepts, an unread one could carry a
    // pipeline this front end does not run.
    expect_reject(variant([](Json& c) { c["image_processor"]["crop_size"] = {10, 10}; }),
                  "crop_size");
    expect_reject(variant([](Json& c) { c["video_processor"] = Json::object(); }),
                  "video_processor");
    expect_reject(variant([](Json& c) { c["image_processor"]["size"]["height"] = 20; }), "tile");
    expect_reject(variant([](Json& c) { c["image_processor"]["size"]["width"] = 41; }), "tile");
    expect_reject(variant([](Json& c) { c["image_processor"]["do_convert_rgb"] = false; }),
                  "do_convert_rgb");
    expect_reject(variant([](Json& c) { c["image_processor"]["do_rescale"] = false; }),
                  "do_rescale");
    expect_reject(variant([](Json& c) { c["image_processor"]["rescale_factor"] = 0.5; }),
                  "rescale_factor");
    expect_reject(variant([](Json& c) { c["image_token"] = "<|image_pad|>"; }), "image_token");
    expect_reject(variant([](Json& c) {
                      c["image_processor"]["image_processor_type"] = "Qwen2VLImageProcessor";
                  }),
                  "image_processor_type");
    // A missing required member of either level: the released bytes always carry them, and an
    // absent one is exactly as unreadable as one holding a different pipeline.
    expect_reject(variant([](Json& c) { c.erase("image_processor"); }), ".image_processor");
    expect_reject(variant([](Json& c) { c.erase("image_token"); }), ".image_token");
    expect_reject(variant([](Json& c) { c.erase("processor_class"); }), ".processor_class");
    expect_reject(variant([](Json& c) { c["image_processor"].erase("do_normalize"); }),
                  "do_normalize");
    // `size` is read member by member: a resize knob of another processor (the shortest-edge of a
    // smart-resize family) is an unread member, not something to ignore.
    expect_reject(variant([](Json& c) { c["image_processor"]["size"]["shortest_edge"] = 1024; }),
                  "shortest_edge");
    // A scalar mean is the mathematically equivalent normalization of [0.5, 0.5, 0.5], and it is
    // refused on purpose: the whitelist is strict about the shape the released checkpoint stores,
    // because an accepted spelling is a form nothing here reads, and a per-channel list is what the
    // compiled RN32 path's three channels are stated in. Same for a scalar std.
    expect_reject(variant([](Json& c) { c["image_processor"]["image_mean"] = 0.5; }),
                  "must contain three values");
    expect_reject(variant([](Json& c) { c["image_processor"]["image_std"] = {0.5, 0.5}; }),
                  "must contain three values");
    expect_reject(variant([](Json& c) { c["image_processor"]["image_mean"] = {"0.5", 0.5, 0.5}; }),
                  "image_mean");
    // A rescale factor that is not a number at all (the JSON string spelling of the released value
    // is not its double) is refused by the same named message as a wrong number.
    expect_reject(
        variant([](Json& c) { c["image_processor"]["rescale_factor"] = "0.00392156862745098"; }),
        "rescale_factor");
    expect_reject(variant([](Json& c) { c["image_processor"]["rescale_factor"] = true; }),
                  "rescale_factor");
    expect_reject("not json at all", "malformed processor_config.json");
    expect_reject(R"json([])json", "malformed processor_config.json");
}

} // namespace

int main() {
    try {
        check_sha256_self_test();
        check_format_detection();
        check_png_bit_exact();
        check_odd_png_bit_exact();
        check_webp_lossless_matches_png();
        check_grayscale_duplication();
        check_jpeg_smoke();
        check_caps();
        check_video_refusal();
        check_processor_config();
        std::cout << "OK inkling2 vision image path\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
