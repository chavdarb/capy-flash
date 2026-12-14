#!/usr/bin/env python3
"""Golden of the Inkling 2 chat prompt that carries images.

Pins, with the installed `transformers` reference, what a two-image conversation with tools expands
to: the rendered `chat_template.jinja` text, the token ids after the processor's placeholder
expansion, the per-image `image_grid_thw` grid, the image placeholder token id, and each image's
token span. `tests/models/inkling2` compares the C++ frontend against the committed JSON
(`tests/fixtures/inkling2_vision/prompt_golden.json`).

Only tokenization runs here: the checkpoint has no vision tower weights, and the prompt pipeline
(`Inkling2Processor`) needs none. The image files are decoded only for their dimensions, which the
grid depends on.

Regenerate (writes the fixture):

    /data/tmp/inkling2-oracle/bin/python tools/inkling2_vision/prompt_golden.py

Check the committed fixture without writing:

    /data/tmp/inkling2-oracle/bin/python tools/inkling2_vision/prompt_golden.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path("/data/models/inkling-2-mini-weights")
OUT = REPO_ROOT / "tests/fixtures/inkling2_vision/prompt_golden.json"

# Two losslessly encoded PNG files from the shared image fixtures: an odd-sized one (129x61 -> 2x4
# tiles) and a single-tile one (40x40 -> 1x1). Both are RGB, so the processor path is the plain
# one (no alpha compositing); the exact bytes are hashed into the fixture.
IMAGES = [
    REPO_ROOT / "tests/fixtures/inkling2/images/img_odd.png",
    REPO_ROOT / "tests/fixtures/inkling2/images/img_small.png",
]

# One trivial function declaration so the tools block (`tool_declare` + sorted-key JSON) is part of
# the pinned prompt. Key order here is irrelevant: the template serializes with sort_keys=true.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

# Two user turns with images and one assistant reply. The second user turn is deliberately odd: two
# text parts around the image (the template emits one <|message_user|><|content_text|> block per
# text part, so the image sits between two separate user headers). Image parts carry no payload; the
# processor matches them to the `images` list by prompt order.
MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image"},
        ],
    },
    {"role": "assistant", "content": "It looks like a noisy patch of colour."},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "And this one?"},
            {"type": "image"},
            {"type": "text", "text": "Compare it with the first."},
        ],
    },
]

# The checkpoint template never reads `add_generation_prompt` (it has no generation prompt; the model
# writes its own <|message_model|> header), but the engine's CompiledChatTemplate sets it true, so the
# oracle does too and checks that it changes nothing. "high" is the template's own default effort
# (0.9), written explicitly so the fixture does not rest on that default.
PROMPT_OPTIONS = {"reasoning_effort": "high"}
ADD_GENERATION_PROMPT = True

TILE = 40  # Inkling2ImageProcessor.size: one merged image token per 40x40 padded tile


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_processor():
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(CHECKPOINT), local_files_only=True)
    print(f"processor: {type(processor).__name__} from {CHECKPOINT} (local_files_only)")
    return processor


def check_processor_contract(processor) -> dict:
    """The prompt path must be the one processor_config.json declares, not a lookalike."""
    config = json.loads((CHECKPOINT / "processor_config.json").read_text())
    image = config["image_processor"]
    assert type(processor).__name__ == config["processor_class"], type(processor).__name__
    assert type(processor.image_processor).__name__ == image["image_processor_type"]
    assert processor.image_token == config["image_token"], (processor.image_token, config["image_token"])
    assert processor.image_token_id == processor.tokenizer.convert_tokens_to_ids(config["image_token"])
    template = (CHECKPOINT / "chat_template.jinja").read_text()
    assert "add_generation_prompt" not in template, "the pinned template gained a generation prompt"
    print(
        f"processor_config: processor_class={config['processor_class']} "
        f"image_processor_type={image['image_processor_type']} image_token={processor.image_token!r} "
        f"(id {processor.image_token_id}) tile size={image['size']} "
        f"rescale_factor={image['rescale_factor']} do_normalize={image['do_normalize']} "
        f"do_convert_rgb={image['do_convert_rgb']}"
    )
    print(
        "processor_config has no patch_size/merge_size field: image_grid_thw is already the merged "
        f"grid ([1, ceil(h/{TILE}), ceil(w/{TILE})]), so prod(grid)==merged token count and the "
        "processor repeats the placeholder exactly that often (no merge division)."
    )
    return config


def render(processor) -> str:
    """Render the template text exactly as the engine's frontend does."""
    rendered = processor.apply_chat_template(
        MESSAGES,
        tools=TOOLS,
        add_generation_prompt=ADD_GENERATION_PROMPT,
        **PROMPT_OPTIONS,
    )
    # The template ignores both switches; prove it so the fixture's rendering is unambiguous.
    without_switch = processor.apply_chat_template(MESSAGES, tools=TOOLS, **PROMPT_OPTIONS)
    without_option = processor.apply_chat_template(MESSAGES, tools=TOOLS, add_generation_prompt=ADD_GENERATION_PROMPT)
    assert without_switch == rendered, "add_generation_prompt changed the rendering"
    assert without_option == rendered, "reasoning_effort changed the rendering (template default moved?)"
    assert isinstance(rendered, str)
    return rendered


def process(processor, rendered: str):
    """The processor's documented prompt path: text with one marker per image, images in prompt order."""
    from PIL import Image

    images = [Image.open(path) for path in IMAGES]
    out = processor(text=[rendered], images=images)
    input_ids = out["input_ids"]
    assert len(input_ids) == 1, "expected a single sequence"
    grid_thw = out["image_grid_thw"].tolist()
    return list(input_ids[0]), grid_thw, images


def runs(ids: list[int], placeholder: int) -> list[list[int]]:
    """Maximal runs of the placeholder token as [begin, end) spans, in prompt order."""
    spans, index = [], 0
    while index < len(ids):
        if ids[index] != placeholder:
            index += 1
            continue
        begin = index
        while index < len(ids) and ids[index] == placeholder:
            index += 1
        spans.append([begin, index])
    return spans


def build(processor) -> dict:
    rendered = render(processor)
    input_ids, grid_thw, images = process(processor, rendered)
    placeholder = processor.image_token
    placeholder_id = processor.image_token_id

    # Rendered text: exactly one marker per image.
    assert rendered.count(placeholder) == len(IMAGES), f"{rendered.count(placeholder)} markers for {len(IMAGES)} images"

    # Spans: one run per image, in prompt order, each as long as its merged token count.
    spans = runs(input_ids, placeholder_id)
    assert len(spans) == len(IMAGES), f"{len(spans)} placeholder runs for {len(IMAGES)} images"
    meta = []
    for path, (t, h, w), span, image in zip(IMAGES, grid_thw, spans, images, strict=True):
        merged = t * h * w
        assert span[1] - span[0] == merged, (span, merged)
        meta.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_file(path),
                "grid": [t, h, w],
                "merged": merged,
                "span": span,
                "height": image.height,
                "width": image.width,
            }
        )

    # Grid vs image size (no resize; ceil-to-tile padding).
    for entry, image in zip(meta, images, strict=True):
        expected = [1, math.ceil(image.height / TILE), math.ceil(image.width / TILE)]
        assert entry["grid"] == expected, (entry["grid"], expected)

    # Whole-sequence consistency: the expanded ids are the plain tokenization of the rendered text
    # with each marker replaced by `merged` copies of the placeholder id, and the length matches.
    base = list(processor.tokenizer(rendered)["input_ids"])
    expected = []
    marker_index = 0
    for token in base:
        if token == placeholder_id:
            expected.extend([placeholder_id] * meta[marker_index]["merged"])
            marker_index += 1
        else:
            expected.append(token)
    assert marker_index == len(IMAGES), (marker_index, len(IMAGES))
    assert expected == input_ids, "expanded ids differ from tokenizing the rendered text"
    assert len(input_ids) == len(expected)
    assert len(input_ids) == len(base) + sum(entry["merged"] - 1 for entry in meta)
    print(f"rendered: {len(rendered)} chars, 1 marker per image ({placeholder})")
    print(f"input_ids: {len(input_ids)} ids = {len(base)} base + {len(input_ids) - len(base)} expansions")
    for entry in meta:
        print(
            f"  {entry['path']}: {entry['width']}x{entry['height']} grid={entry['grid']} "
            f"merged={entry['merged']} span={entry['span']} sha256={entry['sha256']}"
        )

    import numpy
    import PIL
    import torch
    import transformers

    processor_config = json.loads((CHECKPOINT / "processor_config.json").read_text())
    return {
        "provenance": {
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "numpy_version": numpy.__version__,
            "pillow_version": PIL.__version__,
            "checkpoint": str(CHECKPOINT),
            "checkpoint_files": {
                "chat_template.jinja": sha256_file(CHECKPOINT / "chat_template.jinja"),
                "processor_config.json": sha256_file(CHECKPOINT / "processor_config.json"),
                "tokenizer.json": sha256_file(CHECKPOINT / "tokenizer.json"),
            },
            "processor_class": type(processor).__name__,
            "tokenizer_class": type(processor.tokenizer).__name__,
            # Pinned because the token ids start with the tool block, not with a BOS: a frontend that
            # prefixed one would shift every span below.
            "tokenizer_add_bos_token": bool(processor.tokenizer.add_bos_token),
            "tokenizer_bos_token": processor.tokenizer.bos_token,
            "image_processor_class": type(processor.image_processor).__name__,
            "image_token": placeholder,
            "image_processor_size": processor_config["image_processor"]["size"],
            "methods": {
                "load": "AutoProcessor.from_pretrained(<checkpoint>, local_files_only=True)",
                "render": "processor.apply_chat_template(messages, tools=tools, "
                "add_generation_prompt=True, reasoning_effort='high')",
                "process": "processor(text=[rendered], images=[image_a, image_b])",
                "tokenize_rendered": "processor.tokenizer(rendered)",
            },
            "add_generation_prompt": {
                "used": ADD_GENERATION_PROMPT,
                "reason": "the checkpoint template never reads it (no generation prompt: the model "
                "writes its own <|message_model|> header), so the text is identical either way; true "
                "mirrors the engine's CompiledChatTemplate, which sets it, and the generator asserts "
                "the equality",
            },
            "placeholder_expansion": "Inkling2Processor.replace_image_token: image_token * "
            "int(image_grid_thw[i].prod()), one replacement per marker, images in prompt order",
            "offline": "local_files_only=True: no Hub access; the checkpoint directory is the only source",
        },
        "images": [
            {
                "path": entry["path"],
                "sha256": entry["sha256"],
                "height": entry["height"],
                "width": entry["width"],
            }
            for entry in meta
        ],
        "messages": MESSAGES,
        "tools": TOOLS,
        "prompt_options": PROMPT_OPTIONS,
        "rendered_text": rendered,
        "placeholder_id": placeholder_id,
        "input_ids": input_ids,
        "images_meta": [{"grid": entry["grid"], "merged": entry["merged"], "span": entry["span"]} for entry in meta],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with the committed file, no write")
    args = parser.parse_args()

    processor = load_processor()
    check_processor_contract(processor)
    golden = build(processor)
    text = json.dumps(golden, indent=1, sort_keys=True) + "\n"

    if args.verify:
        if not OUT.exists():
            print(f"missing {OUT}", file=sys.stderr)
            return 1
        current = OUT.read_text()
        if current != text:
            print(f"{OUT} differs from a fresh run", file=sys.stderr)
            return 1
        print(f"verified {OUT} ({len(text)} bytes, sha256 {hashlib.sha256(text.encode()).hexdigest()})")
        return 0

    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} bytes, sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
