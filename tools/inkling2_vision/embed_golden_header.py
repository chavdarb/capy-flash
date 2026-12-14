#!/usr/bin/env python3
"""Regenerate tests/fixtures/inkling2_vision/inkling2_vision_golden.h from the committed npz
goldens of that directory (the files tools/inkling2_vision/golden.py wrote and manifest.json
records). The header embeds every array the CPU control-table test compares against, as
little-endian hex strings, plus the SHA-256 the manifest records for each npz it embeds, so the
test can tie the embedded copies to the committed files whenever the source tree is available.

The npz members are ZIP_DEFLATED (golden.py), and the C++ build has no zlib, which is why the
arrays are embedded rather than parsed at run time; nothing about the fixture *content* is
recomputed here, only re-encoded. numpy only, no torch.

Run from the repository root with a numpy interpreter and format like every other C++ header
(the pre-commit clang-format hook does the same to a changed file):

    python3 tools/inkling2_vision/embed_golden_header.py \
      | clang-format --assume-filename=inkling2_vision_golden.h \
      > tests/fixtures/inkling2_vision/inkling2_vision_golden.h
"""

import argparse
import json
import pathlib
import sys
import zipfile

import numpy as np

# The fixtures whose arrays the header embeds. Every table fixture is compared byte-exactly by
# the test; the payload fixtures also carry their source image, so the test can run the whole
# host patch path (source bytes -> payload) against the oracle.
TABLE_FIXTURES = ["img_small", "img_rect", "img_odd", "img_pair"]
PAYLOAD_FIXTURES = ["img_small", "img_odd"]
NORM_FILE = "norm_table.npz"


def npz_members(path: pathlib.Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as zf:
        return {key[:-4]: np.load(zf.open(key)) for key in zf.namelist()}


def to_i32(array: np.ndarray) -> bytes:
    values = array.astype(np.int64)
    if not np.all((values >= -(2**31)) & (values < 2**31)):
        raise SystemExit(f"{array.shape} does not fit int32")
    return values.astype("<i4").tobytes()


def f32_bytes(array: np.ndarray) -> bytes:
    assert array.dtype == np.float32, array.dtype
    return np.ascontiguousarray(array).astype("<f4").tobytes()


def u16_bytes(array: np.ndarray) -> bytes:
    assert array.dtype == np.uint16, array.dtype
    return np.ascontiguousarray(array).astype("<u2").tobytes()


def quoted_hex(raw: bytes, per_line: int = 160) -> str:
    digits = raw.hex()
    return '"\n        "'.join(digits[i : i + per_line] for i in range(0, len(digits), per_line))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture-dir", type=pathlib.Path, default=pathlib.Path("tests/fixtures/inkling2_vision"))
    args = parser.parse_args()
    fix = args.fixture_dir

    manifest = json.loads((fix / "manifest.json").read_text())
    digests = {entry["file"]: entry["sha256"] for entry in manifest["files"]}
    fixtures = manifest["fixtures"]

    out_files: list[str] = []

    def emit(line: str = "") -> None:
        out_files.append(line)

    emit("// Generated file - do not edit. The committed npz fixtures of this directory, written by")
    emit("// tools/inkling2_vision/golden.py, are the numerical authority; regenerate this header from")
    emit("// them with tools/inkling2_vision/embed_golden_header.py piped through clang-format, as the")
    emit("// tool's docstring records.")
    emit("#pragma once")
    emit("")
    emit("namespace ninfer::testing::inkling2_vision {")
    emit("")
    emit("// One fixture's packed control tables, exactly as `<name>_tables.npz` stores them,")
    emit("// little-endian: `grid` int32 [images, 3] (image_grid_thw), `indices` int32 [patches, 4],")
    emit("// `weights` float [patches, 4], `rope` int32 [sequence_rows, 2] (rope_positions_full, the")
    emit("// class rows included), `patch_index` int32 [patches] in the packed sequence, `cu`")
    emit("// int32 [images + 1].")
    emit("struct GoldenTables {")
    emit("    const char* name;")
    emit("    int images;")
    emit("    int patches;")
    emit("    int sequence_rows;")
    emit("    const char* grid;")
    emit("    const char* indices;")
    emit("    const char* weights;")
    emit("    const char* rope;")
    emit("    const char* patch_index;")
    emit("    const char* cu_seqlens;")
    emit("};")
    emit("")
    emit("// One fixture's patch payload and the image it came from, as `<name>_pixels.npz` and")
    emit("// `<name>_image.npz` store them: `source` uint8 [source_height, source_width, 3] before")
    emit("// any processor policy, `grid` int32 [1, 3] (image_grid_thw), and `f32` / `bf16` the")
    emit("// oracle's pixels in tile form [grid_h * grid_w, tile, tile, 3] with tile = merge * patch")
    emit("// - the same values as the payload's [P_sub, 3 * patch * patch] rows under the tower's")
    emit("// reshape, in tile order. `tile_features` is one tile's width, tile * tile * 3.")
    emit("struct GoldenPixels {")
    emit("    const char* name;")
    emit("    int source_height;")
    emit("    int source_width;")
    emit("    int patches;")
    emit("    int tile_features;")
    emit("    const char* grid;")
    emit("    const char* source;")
    emit("    const char* f32;")
    emit("    const char* bf16;")
    emit("};")
    emit("")
    emit("// norm_table.npz: the 257 input levels (0..255 plus the -1 pad), the reference FP32")
    emit("// pixels `RN32((v - 127.5) / 127.5)` with the one BF16 round, and the two deviating")
    emit("// forms the README records - the multiply-subtract form and the unfused two-round form,")
    emit("// FP32 and BF16 bits. `bf16` members are uint16 bit patterns.")
    emit("struct GoldenNorm {")
    emit("    int count;")
    emit("    const char* level;")
    emit("    const char* f32;")
    emit("    const char* bf16;")
    emit("    const char* alt_mulsub_f32;")
    emit("    const char* alt_unfused_f32;")
    emit("    const char* alt_mulsub_bf16;")
    emit("    const char* alt_unfused_bf16;")
    emit("};")
    emit("")
    emit("// The SHA-256 of each embedded npz as committed, straight from manifest.json. The test")
    emit("// recomputes them when the source tree is reachable and fails on a header that drifted")
    emit("// from the fixtures.")
    emit("struct GoldenDigest {")
    emit("    const char* file;")
    emit("    const char* sha256;")
    emit("};")
    emit("")

    emit("inline constexpr GoldenTables kTables[] = {")
    for name in TABLE_FIXTURES:
        d = npz_members(fix / f"{name}_tables.npz")
        fixture = fixtures[name]
        emit("    {")
        emit(f'        .name = "{name}",')
        emit(f"        .images = {d['image_grid_thw'].shape[0]},")
        emit(f"        .patches = {fixture['p_sub']},")
        emit(f"        .sequence_rows = {fixture['seq']},")
        emit(f'        .grid = "{quoted_hex(to_i32(d["image_grid_thw"]))}",')
        emit(f'        .indices = "{quoted_hex(to_i32(d["interp_indices"]))}",')
        emit(f'        .weights = "{quoted_hex(f32_bytes(d["interp_weights"]))}",')
        emit(f'        .rope = "{quoted_hex(to_i32(d["rope_positions_full"]))}",')
        emit(f'        .patch_index = "{quoted_hex(to_i32(d["patch_index"]))}",')
        emit(f'        .cu_seqlens = "{quoted_hex(np.ascontiguousarray(d["cu_seqlens"]).astype("<i4").tobytes())}",')
        emit("    },")
    emit("};")
    emit(f"inline constexpr int kTableCount = {len(TABLE_FIXTURES)};")
    emit("")

    emit("inline constexpr GoldenPixels kPixels[] = {")
    for name in PAYLOAD_FIXTURES:
        pixels = npz_members(fix / f"{name}_pixels.npz")
        image = npz_members(fix / f"{name}_image.npz")["image0"]
        fixture = fixtures[name]
        emit("    {")
        emit(f'        .name = "{name}",')
        emit(f"        .source_height = {image.shape[0]},")
        emit(f"        .source_width = {image.shape[1]},")
        emit(f"        .patches = {fixture['p_sub']},")
        emit(f"        .tile_features = {pixels['pixel_values_f32'][0].size},")
        emit(f'        .grid = "{quoted_hex(to_i32(pixels["image_grid_thw"]))}",')
        emit(f'        .source = "{quoted_hex(np.ascontiguousarray(image).astype(np.uint8).tobytes())}",')
        emit(f'        .f32 = "{quoted_hex(f32_bytes(pixels["pixel_values_f32"]))}",')
        emit(f'        .bf16 = "{quoted_hex(u16_bytes(pixels["pixel_values_bf16_bits"]))}",')
        emit("    },")
    emit("};")
    emit(f"inline constexpr int kPixelCount = {len(PAYLOAD_FIXTURES)};")
    emit("")

    norm = npz_members(fix / NORM_FILE)
    emit("inline constexpr GoldenNorm kNorm = {")
    emit(f"    .count = {norm['input_level'].size},")
    emit(f'    .level = "{quoted_hex(to_i32(norm["input_level"]))}",')
    emit(f'    .f32 = "{quoted_hex(f32_bytes(norm["reference_f32"]))}",')
    emit(f'    .bf16 = "{quoted_hex(u16_bytes(norm["reference_bf16_bits"]))}",')
    emit(f'    .alt_mulsub_f32 = "{quoted_hex(f32_bytes(norm["alt_mulsub_f32"]))}",')
    emit(f'    .alt_unfused_f32 = "{quoted_hex(f32_bytes(norm["alt_unfused_f32"]))}",')
    emit(f'    .alt_mulsub_bf16 = "{quoted_hex(u16_bytes(norm["alt_mulsub_bf16_bits"]))}",')
    emit(f'    .alt_unfused_bf16 = "{quoted_hex(u16_bytes(norm["alt_unfused_bf16_bits"]))}",')
    emit("};")
    emit("")

    embedded = [NORM_FILE]
    embedded += [f"{name}_tables.npz" for name in TABLE_FIXTURES]
    embedded += [f"{name}_pixels.npz" for name in PAYLOAD_FIXTURES]
    embedded += [f"{name}_image.npz" for name in PAYLOAD_FIXTURES]
    emit("inline constexpr GoldenDigest kDigests[] = {")
    for name in embedded:
        emit(f'    {{.file = "{name}", .sha256 = "{digests[name]}"}},')
    emit("};")
    emit(f"inline constexpr int kDigestCount = {len(embedded)};")
    emit("")
    emit("} // namespace ninfer::testing::inkling2_vision")

    sys.stdout.write("\n".join(out_files) + "\n")


if __name__ == "__main__":
    main()
