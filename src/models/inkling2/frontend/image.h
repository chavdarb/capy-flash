#pragma once

// The request-side image path of the Inkling 2 Vision front end (M5 of inkling2-vision-plan.md):
// the container bytes of one image become the `prepare_image()` payload of processor.h. This file
// adds acquisition - format detection, decoding, the per-item cap and the refusal family - on top
// of the committed processor policy, and never changes it.
//
// Decoding. The house decoder is `ninfer::media::decode` (FFmpeg through `decode_image()` with the
// house `Policy`), the same primitive the Qwen3.5 front end uses (`qwen3_5/frontend/
// processor.cpp:300`); no second image library exists and none is added here. FFmpeg auto-probes
// containers, so the supported set is gated explicitly by magic bytes before decoding: PNG, JPEG
// and WebP, each refused by name before the decoder sees anything else. `decode_image()` takes the
// first displayed frame and applies EXIF/rotation metadata (`decode.cpp:566-615`), matching the
// oracle's `load_image` exif transpose.
//
// RGB conversion (the oracle's `do_convert_rgb`). The oracle is
// `Inkling2ImageProcessor` (`image_processing_inkling2.py:43-70`, byte-identical between the
// fixture's v5.23.0 snapshot and the installed 5.27.1, `tools/inkling2_vision/README.md`
// "Oracle provenance"): grayscale images gain RGB by repeating the luma (`tvF.grayscale_to_rgb`,
// `image_processing_backends.py` `convert_to_rgb`), which is also what the decoder's sws
// gray->RGB24 conversion and PIL's `convert("RGB")` do, so they agree bit for bit.
//
//   * CMYK JPEG: the decoder converts it through FFmpeg's sws, the oracle through PIL; the two are
//     not pinned bit-equal (nor is the Qwen route). No golden covers it; it is smoke-qualified.
//   * Alpha: both byte routes drop it identically. The oracle reads request bytes through
//     `load_image`, whose last steps are `exif_transpose` then `convert("RGB")`
//     (`image_utils.py:514-515`), and PIL discards alpha - and a palette PNG's tRNS index - without
//     blending; the reused house primitive asks sws for RGB24 (`decode.cpp:294`) and its
//     white-composite path (`decode.cpp:313-326`) runs only for video frames. The two are
//     bit-identical (checked with transformers 5.27.1 over RGBA PNG, RGBA WebP and palette PNG with
//     tRNS). The 8-px checkerboard of 204/153 with
//     `((rgba * a + bg * (255 - a) + 127) // 255)` (`image_processing_inkling2.py:51, 59-70`,
//     `tools/inkling2_vision/README.md` answer (c)) is reached only when the caller hands the
//     processor a 4-channel image or tensor - the golden-harness route, where `process_image` turns
//     a PIL image with `has_transparency_data` into RGBA - and there a transparent region can
//     deviate by up to the full level range (|bg - rgb| <= 255). No M0 golden covers an alpha
//     fixture and changing the shared decoder would move the Qwen route, so the fix stays an alpha
//     golden and a composite in the decoder, not one inside this model.
//
// The cap (D7). `--max-vision-tokens` is the merged-token ceiling of one item
// (`product/vision_options.h:18`), and its Inkling 2 model value is 4096
// (`kMaximumVisionItemMergedTokens`): one merged token is one 40-px tile, so a capped image spans
// at most 4096 tiles and `4 * 4096 = 16384` sub-patch rows, the P_sub extent registered for the
// tower's linears (plan §2.6: "P_sub in {4, ..., 4 * max_vision_tokens}", "merged V in
// [1, max_vision_tokens]"; the M0 fixture set records the "near-max 4096 cap"). An image past the
// ceiling is refused by name before its payload is allocated - never downscaled, because
// downscaling deviates from the oracle (D7, notes/vision-baselines/02). This is the per-item cap
// only: the plan gives the per-prompt aggregate and the `--max-vision-tokens` flag wiring to the
// request path (plan §1 "frontend/frontend.cpp EDIT max_item_vision_tokens wiring", M7/M8), which
// calls `prepare_image_item()` with its own ceiling.
//
// Video (D6). Refusal by construction: this acquisition API takes the bytes of one encoded image,
// the decoder returns its first frame, and `image_grid()` always yields `temporal = 1`, so no
// input path can build a multi-frame grid. The error path an `image_grid_thw` with `t > 1` would
// hit at the M7/M8 handoff is pinned and tested: `patch_row_count()` refuses it with "vision
// patches come from one frame: a multi-frame grid is video" (processor.cpp). An animated container
// either contributes its base frame or contributes nothing at all: APNG decodes as a frame
// sequence and this path takes its first frame, while FFmpeg 6.1 has no animated-WebP support - it
// skips ANIM and ANMF and reports "image data not found" - so a VP8X/ANIM/ANMF file never reaches
// a frame and comes back as a named InvalidMedia, pinned by
// tests/fixtures/inkling2/images/img_animated.webp.
//
// The processor-config cross-check (M5 item B): the artifact stores the checkpoint's
// `processor_config.json` verbatim (M1); nothing else validates its pixel semantics against the
// bound `VisionConfig`. `check_processor_config()` takes the stored bytes as an input parameter -
// the same shape as the Qwen front end validating its loaded resource bytes
// (`qwen3_5/frontend/frontend.cpp:164-201`) - and refuses anything the compiled pipeline cannot
// produce: the fused `RN32((v - 127.5) / 127.5)` fast path is the only normalization that exists,
// the 40-px ceil-tile policy is the only geometry (no resize), and an unread member could carry a
// pipeline this front end does not run.

#include "models/inkling2/config.h"
#include "models/inkling2/frontend/processor.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// The acquisition error family, mirroring the Qwen front end's ProcessorError kinds:
// BudgetExceeded for a cap or media budget the request exceeded, InvalidMedia for a container the
// path does not read or bytes the decoder cannot produce a frame from.
enum class ImageErrorKind {
    BudgetExceeded,
    InvalidMedia,
};

class ImageError final : public std::runtime_error {
public:
    ImageError(ImageErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ImageErrorKind kind() const noexcept { return kind_; }

private:
    ImageErrorKind kind_;
};

// The containers the path advertises, detected by magic bytes before the decoder is asked.
enum class ImageFormat {
    Png,
    Jpeg,
    WebP,
};

[[nodiscard]] std::string_view image_format_name(ImageFormat format) noexcept;

// The magic-bytes gate: PNG (8-byte signature), JPEG (SOI) and WebP (RIFF....WEBP whose first
// chunk is VP8, VP8L or VP8X - four bytes at offset 12, so 16 bytes of buffer are needed to read
// it). An empty buffer or any other leading bytes are refused with an ImageError(InvalidMedia)
// naming the supported set, before any allocation.
[[nodiscard]] ImageFormat detect_image_format(std::span<const std::uint8_t> bytes);

// One decoded image, owning its RGB8 bytes; `view()` borrows them for `prepare_image()`.
struct DecodedImage {
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> rgb;

    [[nodiscard]] RgbImage view() const {
        return RgbImage{
            .width = width, .height = height, .rgb = std::span<const std::uint8_t>(rgb)};
    }
};

// The decoder pixel bound one merged-token ceiling implies (the M7 cap ordering, wired into the
// acquisition below): an image the ceiling accepts covers at most `max_merged_tokens` tiles, so
// neither side needs more than `ceil(sqrt(max_merged_tokens))` tiles, and one ceil-cut adds at most
// one partly-padded tile row and column. The bound is therefore
// `(ceil(sqrt(max_merged_tokens)) + 1)^2 * tile^2` - 6.76 Mpx at the 4096 ceiling - and any image
// past it is refused by `inspect_image()` before RGB8 is materialized, so no payload the cap
// refuses is ever sized. An image the ceiling accepts (at most 6.5536 Mpx) always fits the bound.
[[nodiscard]] std::uint64_t decoded_pixels_bound_within_cap(const VisionConfig& config,
                                                            std::uint64_t max_merged_tokens);

// The encoded-bytes bound of one acquisition when the caller carries no request-level budget of
// its own: the house decoder's default (256 MiB).
inline constexpr std::uint64_t kDefaultMaximumEncodedImageBytes = 256ULL << 20;

// detect_image_format() followed by the house decode (first frame, EXIF applied) under the Policy
// of `max_encoded_bytes` and the cap-derived `decoded_pixels_bound_within_cap(config,
// max_merged_tokens)`, with `inspect_image()` run first so the decoder refuses before a payload is
// sized (the Qwen front end's ordering, `qwen3_5/frontend/processor.cpp:433-441, 897-905`). Media
// decode budget refusals keep the BudgetExceeded kind and their decoder wording, corrupt frames
// become InvalidMedia, both as ImageError.
[[nodiscard]] DecodedImage
decode_image(const VisionConfig& config, std::span<const std::uint8_t> bytes,
             std::uint64_t max_merged_tokens,
             std::uint64_t max_encoded_bytes = kDefaultMaximumEncodedImageBytes);

// The per-item merged-token ceiling of the Inkling 2 Vision path: the model value of
// --max-vision-tokens, in merged (text) tokens of one image; see the cap paragraph above. The flag
// accepts more - [kMinimumMaxVisionTokens, kMaximumMaxVisionTokens] = 64..16384 (types.h), and an
// unset flag keeps 16384 - and this model value is the tighter of the two, because the tower's
// linears register `P_sub` for 4 * 4096 rows. M7 passes the CONFIGURED ceiling clamped to this
// constant: a request asking for a larger ceiling is served the model's 4096, so the only possible
// deviation from the flag's promise is under-permission (an image the flag advertises is refused),
// never a grid past the registered extents. M8 amends `docs/serving/options.md`, whose "resized"
// wording does not hold for this model - oversized images are refused (D7).
inline constexpr std::uint64_t kMaximumVisionItemMergedTokens = 4096;

// The model value stays inside the --max-vision-tokens range it is one value of (the precedent is
// the equal tie `qwen3_5/frontend/frontend.cpp:64`).
static_assert(kMaximumVisionItemMergedTokens >= kMinimumMaxVisionTokens &&
              kMaximumVisionItemMergedTokens <= kMaximumMaxVisionTokens);

// The tile grid of one `height` x `width` image within the per-item ceiling: `image_grid()` plus
// the D7 cap check, so the refusal happens before a payload is sized or allocated. Refusals:
// ImageError(BudgetExceeded) past `max_merged_tokens` merged tokens; the grid-extent refusals of
// `image_grid()` themselves.
[[nodiscard]] VisionGrid image_grid_within_cap(const VisionConfig& config, std::uint32_t height,
                                               std::uint32_t width,
                                               std::uint64_t max_merged_tokens);

// One decoded image's payload: the capped grid check, then the committed `prepare_image()`.
[[nodiscard]] PreparedPatches
prepare_image_item(const VisionConfig& config, const RgbImage& image,
                   std::uint64_t max_merged_tokens = kMaximumVisionItemMergedTokens);

// The whole single-image acquisition path: detect, inspect, decode (under the cap-derived Policy),
// cap, prepare. The bytes are one encoded image; an animated container contributes its base frame
// (APNG) or is refused by the decoder as holding no frame (animated WebP, see the video paragraph).
// Video is D6-refused at the request layer, and any t > 1 grid hits the pinned patch_row_count()
// refusal. The M8 request path passes the request's own `max_encoded_bytes` (its media budget);
// the default is the house 256 MiB.
[[nodiscard]] PreparedPatches
prepare_encoded_image(const VisionConfig& config, std::span<const std::uint8_t> bytes,
                      std::uint64_t max_merged_tokens = kMaximumVisionItemMergedTokens,
                      std::uint64_t max_encoded_bytes = kDefaultMaximumEncodedImageBytes);

// Cross-check the stored `processor_config.json` bytes of the processor resource against the bound
// `VisionConfig` and the compiled pixel pipeline (the Qwen front end's validate_pixel_pipeline is
// the precedent). Everything is refused with a named std::invalid_argument: malformed JSON, an
// unread member at either level, a pipeline flag not enabled, mean/std/rescale other than the
// 0.5 / 0.5 / 1/255 that fuse into the compiled RN32((v - 127.5) / 127.5) fast path, a `size`
// that is not the single tile of `merge_size * patch_size` pixels, an emitted patch/merge/temporal
// member that disagrees with the `VisionConfig`, and an `image_token` that is not the placeholder
// prompt_layout.cpp expands. Returns nothing: the bytes stay stored, the result is the refusal.
void check_processor_config(std::string_view processor_config_json, const VisionConfig& vision);

} // namespace ninfer::models::inkling2::frontend
