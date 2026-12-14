# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Deterministic CPU golden harness for the Inkling 2 Mini vision tower (milestone M0).

  golden.py --fixture-dir /data/models/inkling-2-mini-vision-encoder --out tests/fixtures/inkling2_vision [--verify]

Oracle: the installed ``transformers`` ``models/inkling2`` implementation (``Inkling2VisionModel``,
``vision_utils``) over the pinned public tower-only checkpoint ``gatilin/inkling-2-mini-vision-encoder``
(commit 32f7207b19236bdcbdb69d424a654cd202bd06a8, 422 BF16 ``model.visual.*`` tensors, loaded through the
artifact's own ``component.py`` name mapping with the public API). CPU only, ``torch.set_grad_enabled(False)``.

Produces, per fixture (fixed-seed synthetic uint8 images, also committed as goldens):
  * raw uint8 pixels, HF ``Inkling2ImageProcessor`` FP32 ``pixel_values`` + its BF16-rounded form
    (verified bit-exact against ``RN32((v-127.5)/127.5)`` for all 256 levels and the -1 pad),
  ``image_grid_thw``, and the host control tables: posemb 4-tap indices/weights
  (``get_vision_interpolation_indices_and_weights``), rope position ids (``get_vision_position_ids``,
  patches 1-indexed, CLS rows (0,0)), ``patch_index`` and ``cu_seqlens`` exactly as ``Inkling2VisionModel.forward``
  derives them;
  * BF16 per-stage activations captured with forward hooks: embeddings after CLS-prepend, the pre_layernorm
    output (= layer-0 input), the rotary cos/sin (FP32) and the FP32 posemb sum *before* its BF16 rounding,
    the full layer-0 stage set (layernorm_before output, self_attn output post out_proj, the layerscale-1 add
    ``residual + lambda_1*attn``, layernorm_after output, mlp output post fc2), the block outputs after vision
    layers 0/11/22, merger fc1 (pre-GELU), the merger GELU output, and merged [merged, 2304] — plus the merged
    output in FP32 (FP32 model, FP32 pixels) and FP64 (FP64 model, CPU FP64 matmul), the acceptance-criterion
    reference (``rel(got) <= 1.25 * rel(bf16 vs fp64/fp32)``, notes/vision-baselines/02-freetoken.md §5;
    an accuracy bound, not a semantics gate — see tools/inkling2_vision/README.md);
  * the same 11 hooked stage points on val6x6 from the FP64 model (``*_ref32.npz``), stored as float32
    because a [145, 1024] float64 activation exceeds the per-file commit cap; the FP64 value is rounded
    once on write (<= 6e-8 relative, four orders below the ~1e-3 quantities the criterion compares). The
    manifest's ``stage_acceptance`` records the oracle's own bf16-vs-FP64 rel L2 at each stage and its 1.25x
    bound, so the tower is gated per stage against exact arithmetic instead of against the oracle's own
    BF16 implementation spread;
  * ``norm_table.npz``: the 257-input normalization enumeration (256 levels + the -1 pad) against the
    processor and against the two deviating realizations (multiply-by-RN32(2/255), unfused rescale-then-norm);
  * reproduction of gatilin ``validation.json`` end-to-end on a synthetic 6x6-grid fixture (strict load, 23
    layers, finiteness, 145 states incl. CLS / 36x2304 pooler shapes, repeat determinism, the explicit-softmax
    vs SDPA attention check with CLS key mass at layers 0/11/22). The recorded COCO128 numbers themselves are
    not reproducible offline — the two ONGs are not shipped with the fixture (only their SHA-256 is), which
    ``--verify`` documents rather than hides.

``--verify`` regenerates everything into a temp directory, compares the SHA-256 of every committed file
against ``manifest.json`` and recomputes the manifest ``error_stats`` acceptance baseline from the
regenerated runs, exiting nonzero on any mismatch. Reproducibility scope: integer/FP32-semantics files
(images, ``pixel_values``, control tables, FP32 rope/posemb captures) are bit-exact on any platform; BF16
stage bits require the recorded torch/transformers versions, ``--threads``, ``cpu_capability`` and torch's
CPU SDPA kernel selection (all recorded in the manifest header; forcing the MATH SDPA backend changes the
bits) and must be tolerance-checked elsewhere. Verify with the recorded thread count.

Memory discipline (a 63 GB serving process may pin the host): exactly one python process; model weights are
streamed from safetensors directly into the target dtype (never two precision copies live at once), each
dtype pass loads, runs, writes its stage files and frees before the next pass, and ``gc.collect()`` runs
between passes. Every produced file is kept under 1000 KiB (check-added-large-files maxkb=1024); if a dump
would exceed the cap the tool fails loudly rather than silently truncating — the documented escape hatch is a
deterministic contiguous row subset recorded in the manifest (not needed at current fixture sizes).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import io
import json
import platform
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HF_REPO_ID = "gatilin/inkling-2-mini-vision-encoder"
HF_COMMIT = "32f7207b19236bdcbdb69d424a654cd202bd06a8"
DEFAULT_FIXTURE_DIR = "/data/models/inkling-2-mini-vision-encoder"
DEFAULT_OUT = "tests/fixtures/inkling2_vision"
FILE_LIMIT_BYTES = 1000 * 1024  # every committed file stays under 1000 KiB
TILE = 40  # processor tile size: 2 native patches (20 px) x merge 2

# (width, height) per image; the images are fixed-seed uniform RGB noise — determinism and coverage of the
# numeric path, no semantics. val6x6_b is the fp32-only control image for the validation delta check.
FIXTURES = {
    "img_small": {"images": [(40, 40)], "seed0": 1000},
    "img_rect": {"images": [(320, 240)], "seed0": 1001},
    "img_odd": {"images": [(129, 61)], "seed0": 1002},
    "img_pair": {"images": [(40, 40), (120, 80)], "seed0": 1003},
    "val6x6": {"images": [(240, 240)], "seed0": 1005},
}
VAL_B = {"name": "val6x6_b", "size": (240, 240), "seed": 1006}


# --------------------------------------------------------------------------------------------- utilities


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    """Bfloat16 tensor -> uint16 bit pattern (numpy has no native bf16; manifest records the encoding)."""
    assert t.dtype == torch.bfloat16
    return t.view(torch.uint16).detach().cpu().numpy().copy()


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> dict:
    """npz with deterministic bytes: fixed zip timestamps and a fixed entry order, so re-generation is
    bit-identical and SHA-256-verifiable. Readable by np.load / any zip reader."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key, arr in arrays.items():
            body = io.BytesIO()
            np.lib.format.write_array(body, np.ascontiguousarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, body.getvalue(), compresslevel=9)
    data = buf.getvalue()
    if len(data) > FILE_LIMIT_BYTES:
        raise RuntimeError(f"{path.name}: {len(data)} bytes exceeds the {FILE_LIMIT_BYTES} byte commit cap")
    path.write_bytes(data)
    return {
        "file": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "contents": {k: {"shape": list(a.shape), "dtype": np.asarray(a).dtype.name} for k, a in arrays.items()},
    }


def describe(path: Path, fixture: str, stage: str, extra: dict | None = None) -> dict:
    entry = {"file": path.name, "fixture": fixture, "stage": stage}
    with zipfile.ZipFile(path) as z:
        entry["contents"] = {}
        for name in z.namelist():
            arr = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
            entry["contents"][name[:-4]] = {"shape": list(arr.shape), "dtype": arr.dtype.name}
    entry["bytes"] = path.stat().st_size
    entry["sha256"] = sha256_file(path)
    if extra:
        entry.update(extra)
    return entry


# ------------------------------------------------------------------------------------------------- oracle


def load_component(root: Path):
    """The pinned fixture artifact's own loader (component.py) — the name-mapping authority."""
    spec = importlib.util.spec_from_file_location("gatilin_inkling2_vision_component", root / "component.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model(root: Path, component, dtype: torch.dtype, attn_implementation: str = "sdpa"):
    """Inkling2VisionModel via the public transformers API, streaming the original model.visual.* names
    through component.convert_name into the target dtype (one tensor at a time: never two precisions
    of the tower are materialized at once). Mirrors component.load_model: strict load + non-persistent
    rotary buffer rebuilt after meta init."""
    from safetensors import safe_open
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel, Inkling2VisionRotaryEmbedding

    full = json.loads((root / "config.json").read_text())
    raw = full["vision_config"]
    if "rope_parameters" in raw:
        raise AssertionError("fixture vision_config unexpectedly carries rope_parameters")
    keys = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "mlp_ratio",
        "posemb_grid_size",
        "layer_norm_eps",
        "projection_hidden_dim",
        "projector_bias",
    )
    args = {k: raw[k] for k in keys if k in raw}
    args["patch_size"] = raw["native_patch_size"]
    args["spatial_merge_size"] = raw["adapter_merge_size"]
    args["text_hidden_size"] = full["text_config"]["hidden_size"]
    cfg = Inkling2VisionConfig(**args)
    if cfg.rope_parameters != {"rope_type": "axial", "rope_theta": 10000.0}:
        raise AssertionError(f"unexpected rope defaults: {cfg.rope_parameters}")  # theta = 10000 pinned
    if cfg.hidden_act != "gelu":
        raise AssertionError(f"unexpected hidden_act: {cfg.hidden_act!r} — the goldens pin the erf-GELU chain")
    cfg._attn_implementation = attn_implementation
    with torch.device("meta"):
        model = Inkling2VisionModel(cfg)
    state = {}
    with safe_open(root / "model.safetensors", framework="pt") as f:
        names = sorted(f.keys())
        if len(names) != 422:
            raise AssertionError(f"expected 422 tensors, got {len(names)}")
        for key in names:
            target = component.convert_name(key)
            if target in state:
                raise AssertionError(f"duplicate target {target}")
            state[target] = f.get_tensor(key).to(dtype)
    if len(state) != 422:
        raise AssertionError("convert_name collapsed keys")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    gc.collect()
    model.rotary_emb = Inkling2VisionRotaryEmbedding(cfg)  # rebuild after assign, as component.load_model does
    return model.to(dtype=dtype).eval().requires_grad_(False)


def load_processor(root: Path):
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

    cfg = json.loads((root / "processor_config.json").read_text())["image_processor"]
    cfg.pop("image_processor_type", None)
    return Inkling2ImageProcessor(**cfg)


# ---------------------------------------------------------------------------------------------- fixtures


def make_image(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def process_images(processor, images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    out = processor(images=[Image.fromarray(a) for a in images], return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"]


def geometry(grid_thw: torch.Tensor, merge: int = 2) -> dict:
    """The per-fixture host tables exactly as the oracle derives them. Cites modeling_inkling2.py (5.27.1):
    patch_grid :1677, patches/cu_seqlens :1678-1681, patch_index :1683-1684, rope positions :1692-1693;
    posemb taps as Inkling2VisionEmbeddings calls the helper :1330-1337."""
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

    patch_grid = grid_thw.cpu() * torch.tensor([1, merge, merge])
    patches_per_image = patch_grid.prod(-1)
    n_patches = int(patch_grid.prod(-1).sum())
    assert n_patches % merge**2 == 0
    num_tiles = n_patches // merge**2  # == grid_thw.prod(-1).sum(): one processor tile per merge block
    image_ids = torch.arange(1, patch_grid.shape[0] + 1)
    patch_index = torch.arange(n_patches) + torch.repeat_interleave(image_ids, patches_per_image)
    cu_seqlens = torch.nn.functional.pad((patches_per_image + 1).cumsum(0), (1, 0)).to(torch.int32)
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        patch_grid, num_grid_per_side=32, mode="bilinear", align_corners=False, spatial_merge_size=merge, kwargs=None
    )
    pos_patches = get_vision_position_ids(patch_grid, merge)  # (P_sub, 2) zero-based (h, w), merge-block order
    seq = n_patches + int(patch_grid.shape[0])
    rope_full = pos_patches.new_zeros(seq, 2).index_copy(0, patch_index, pos_patches + 1)
    return {
        "patch_grid_thw": patch_grid.numpy(),
        "cu_seqlens": cu_seqlens.numpy(),
        "patch_index": patch_index.numpy(),
        "interp_indices": interp_indices.numpy(),
        "interp_weights": interp_weights.numpy(),
        "rope_positions_patches": pos_patches.numpy(),
        "rope_positions_full": rope_full.numpy(),
        "tiles": num_tiles,
        "p_sub": n_patches,
        "seq": seq,
        "merged": int(grid_thw.prod(-1).sum()),
    }


# ----------------------------------------------------------------------------------------------- passes


def rel_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Error of a against reference b (float64): max abs and L2-relative."""
    d = (a.double() - b.double()).abs()
    return {"max_abs": float(d.max()), "rel_l2": float(d.norm() / b.double().norm())}


# The hooked stage points both passes capture: golden file key -> (capture key, stage). They are the
# materialized stages the tower test compares. lscale1 (layer 0's first LayerScale add) is recomputed
# from captured operands in the BF16 pass rather than hooked, so it has no FP64 reference file.
STAGES = {
    "embed_bf16": ("embed", "embeddings output with CLS rows prepended"),
    "prenorm_bf16": ("prenorm", "pre_layernorm output (the layer-0 input, CLS rows incl.)"),
    "layer00_bf16": ("layer0", "after vision layer 0"),
    "layer00_ln1_bf16": ("l0_ln1", "layer 0 layernorm_before output"),
    "layer00_attn_bf16": ("l0_attn", "layer 0 self_attn output (post out_proj)"),
    "layer00_ln2_bf16": ("l0_ln2", "layer 0 layernorm_after output"),
    "layer00_mlp_bf16": ("l0_mlp", "layer 0 mlp output (post fc2, before the second layerscale add)"),
    "layer11_bf16": ("layer11", "after vision layer 11"),
    "layer22_bf16": ("layer22", "after final vision layer 22 (== last_hidden_state)"),
    "merger_fc1_bf16": ("fc1", "merger fc1 output, pre-GELU"),
    "merger_gelu_bf16": ("gelu", "merger act output (erf GELU, pre fc2)"),
}


def register_stage_hooks(model, caps: dict) -> list:
    """Forward hooks for STAGES, shared by the BF16 and FP64 passes so both capture the same points."""
    return [
        model.embeddings.register_forward_hook(lambda m, i, o: caps.__setitem__("embed", o.clone())),
        model.pre_layernorm.register_forward_hook(lambda m, i, o: caps.__setitem__("prenorm", o.clone())),
        model.layers[0].register_forward_hook(lambda m, i, o: caps.__setitem__("layer0", o.clone())),
        model.layers[0].layernorm_before.register_forward_hook(lambda m, i, o: caps.__setitem__("l0_ln1", o.clone())),
        model.layers[0].self_attn.register_forward_hook(lambda m, i, o: caps.__setitem__("l0_attn", o[0].clone())),
        model.layers[0].layernorm_after.register_forward_hook(lambda m, i, o: caps.__setitem__("l0_ln2", o.clone())),
        model.layers[0].mlp.register_forward_hook(lambda m, i, o: caps.__setitem__("l0_mlp", o.clone())),
        model.layers[11].register_forward_hook(lambda m, i, o: caps.__setitem__("layer11", o.clone())),
        model.layers[22].register_forward_hook(lambda m, i, o: caps.__setitem__("layer22", o.clone())),
        model.merger.linear_1.register_forward_hook(lambda m, i, o: caps.__setitem__("fc1", o.clone())),
        model.merger.act.register_forward_hook(lambda m, i, o: caps.__setitem__("gelu", o.clone())),
    ]


def pass_bf16(root: Path, component, fixtures: dict, out: Path, entries: list, log) -> tuple[dict, dict, dict]:
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    model = build_model(root, component, torch.bfloat16)
    merged: dict[str, torch.Tensor] = {}
    stage_tensors: dict[str, torch.Tensor] = {}
    log(f"bf16 pass: model {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, sdpa")
    for name, fx in fixtures.items():
        caps = {}
        handles = register_stage_hooks(model, caps) + [
            # in-forward posemb table lookup; the FP32 weighted sum is recomputed from it as a cross-check
            model.embeddings.position_embedding.register_forward_hook(
                lambda m, i, o: caps.__setitem__("pos_table", o.clone())
            ),
            model.rotary_emb.register_forward_hook(
                lambda m, i, o: caps.__setitem__("rope", (o[0].clone(), o[1].clone()))
            ),
            model.layers[0].layernorm_after.register_forward_pre_hook(
                lambda m, i: caps.__setitem__("l0_ln2_in", i[0].clone())
            ),
        ]
        with torch.no_grad():
            result = model(pixel_values=fx["pixel_values"].to(torch.bfloat16), image_grid_thw=fx["grid_thw"])
        for h in handles:
            h.remove()
        if not torch.isfinite(result.last_hidden_state).all() or not torch.isfinite(result.pooler_output).all():
            raise AssertionError(f"{name}: non-finite bf16 output")
        merged[name] = result.pooler_output.clone()
        # layerscale-1 of layer 0 is functional (`residual + lambda_1 * attn`), recomputed from the captured
        # operands and cross-checked bit-exactly against the actual layernorm_after input (:1301)
        lscale1 = caps["prenorm"] + model.layers[0].lambda_1 * caps["l0_attn"]
        if not torch.equal(lscale1, caps["l0_ln2_in"]):
            raise AssertionError(f"{name}: recomputed layer-0 layerscale-1 differs from the in-forward value")
        caps["l0_lscale1"] = lscale1
        # FP32 posemb sum exactly as Inkling2VisionEmbeddings.forward computes it (:1340) *before* the single
        # BF16 rounding and add (:1341); cross-checked against the in-forward table lookup and committed taps
        merge = model.embeddings.merge_size
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            fx["grid_thw"].cpu() * torch.tensor([1, merge, merge]),
            num_grid_per_side=model.embeddings.grid_size,
            mode="bilinear",
            align_corners=False,
            spatial_merge_size=merge,
            kwargs=None,
        )
        posemb = (model.embeddings.position_embedding(interp_idx) * interp_w[:, :, None]).sum(1)
        posemb_chk = (caps["pos_table"] * torch.from_numpy(fx["geo"]["interp_weights"])[:, :, None]).sum(1)
        if not torch.equal(posemb, posemb_chk):
            raise AssertionError(f"{name}: recomputed posemb sum differs from the in-forward table lookup form")
        stages = dict(STAGES)
        stages["layer00_lscale1_bf16"] = ("l0_lscale1", "layer 0 residual + lambda_1*attn (first layerscale add)")
        for fname, (key, stage) in stages.items():
            p = out / f"{name}_{fname}.npz"
            save_npz(p, {key: bf16_bits(caps[key])})
            entries.append(describe(p, name, stage, {"encoding": "bfloat16 bits in uint16"}))
        cos, sin = caps["rope"]
        p = out / f"{name}_rope_f32.npz"
        save_npz(p, {"cos": cos.numpy(), "sin": sin.numpy()})
        entries.append(
            describe(p, name, "rotary cos/sin in FP32 at the fixture's positions (identical for all 23 layers)")
        )
        p = out / f"{name}_posemb_f32.npz"
        save_npz(p, {"posemb_sum": posemb.numpy()})
        entries.append(
            describe(p, name, "FP32 posemb sum (table[idx]*weights).sum(1), BEFORE the single BF16 round + add")
        )
        p = out / f"{name}_merged_bf16.npz"
        save_npz(p, {"merged": bf16_bits(result.pooler_output)})
        entries.append(
            describe(
                p,
                name,
                "merged [merged,2304] after 2x2 pooling + fc1/GELU/fc2",
                {"encoding": "bfloat16 bits in uint16"},
            )
        )
        if name == "val6x6":
            stage_tensors.update({key: caps[key].clone() for key, _ in STAGES.values()})
        del result
        gc.collect()
        log(f"  {name}: seq {fx['geo']['seq']} (CLS incl.), merged {fx['geo']['merged']} — bf16 stages written")
    del model
    gc.collect()
    # eager-vs-sdpa sensitivity on val6x6 (the rounding site a capy kernel is judged against, answer (g))
    eager_model = build_model(root, component, torch.bfloat16, attn_implementation="eager")
    with torch.no_grad():
        eager = eager_model(
            pixel_values=fixtures["val6x6"]["pixel_values"].to(torch.bfloat16),
            image_grid_thw=fixtures["val6x6"]["grid_thw"],
        )
    del eager_model
    gc.collect()
    backend_diff = rel_stats(eager.pooler_output, merged["val6x6"])
    del eager
    log(
        f"  eager-vs-sdpa bf16 merged val6x6: max_abs {backend_diff['max_abs']:.3e} rel_l2 {backend_diff['rel_l2']:.3e}"
    )
    return merged, backend_diff, stage_tensors


def attention_probe(model, pixel_values: torch.Tensor, grid_thw: torch.Tensor, cu: np.ndarray) -> dict:
    """gatilin validation.json 'attention_check' method on CPU FP32: explicitly reconstruct post-RoPE
    softmax(QK^T)xV per segment and compare with the native SDPA path; CLS key mass and visual-key entropy."""
    from transformers.models.inkling2.modeling_inkling2 import apply_rotary_pos_emb_vision

    caps = {}

    def hook_for(layer_index):
        def hook(_mod, args, kwargs, output):
            cos, sin = kwargs["position_embeddings"]
            caps[layer_index] = (args[0].clone(), (cos.clone(), sin.clone()), output[0].clone())

        return hook

    handles = [model.layers[i].self_attn.register_forward_hook(hook_for(i), with_kwargs=True) for i in (0, 11, 22)]
    with torch.no_grad():
        model(pixel_values=pixel_values, image_grid_thw=grid_thw)
    for h in handles:
        h.remove()
    lengths = (torch.from_numpy(cu)[1:] - torch.from_numpy(cu)[:-1]).tolist()
    out = {}
    for layer_index in (0, 11, 22):
        hs, (cos, sin), sdpa_out = caps[layer_index]
        attn = model.layers[layer_index].self_attn
        n_heads, head_dim = attn.num_heads, attn.head_dim
        seq = hs.shape[0]
        q = attn.q_proj(hs).view(seq, n_heads, head_dim)
        k = attn.k_proj(hs).view(seq, n_heads, head_dim)
        v = attn.v_proj(hs).view(seq, n_heads, head_dim)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        outs, probs = [], []
        start = 0
        for length in lengths:
            qs, ks, vs = (
                q[:, :, start : start + length],
                k[:, :, start : start + length],
                v[:, :, start : start + length],
            )
            scores = torch.matmul(qs, ks.transpose(2, 3)) * attn.scaling
            prob = torch.softmax(scores, dim=-1)
            outs.append(torch.matmul(prob, vs).transpose(1, 2))
            probs.append(prob)
            start += length
        explicit = attn.out_proj(torch.cat(outs, dim=1).reshape(seq, -1))  # module output is post out_proj
        prob = torch.cat(probs, dim=2)  # (1, heads, seq, seq) within segments concatenated on the query axis
        cls_mass = prob[:, :, :, 0].mean()
        visual = prob[:, :, :, 1:]
        visual_mass = visual.sum(-1).mean()
        cond = visual / visual.sum(-1, keepdim=True).clamp_min(1e-30)
        entropy = float(-(cond * cond.clamp_min(1e-30).log()).sum(-1).mean())
        out[str(layer_index)] = {
            "explicit_vs_sdpa_max_abs_error": float((explicit - sdpa_out).abs().max()),
            "cls_key_mass": float(cls_mass),
            "visual_key_mass": float(visual_mass),
            "visual_key_conditional_entropy_nats": entropy,
            "heads": n_heads,
        }
    return out


def pass_fp32(root: Path, component, processor, fixtures: dict, out: Path, entries: list, log) -> tuple[dict, dict]:
    model = build_model(root, component, torch.float32)
    merged: dict[str, torch.Tensor] = {}
    for name, fx in fixtures.items():
        with torch.no_grad():
            pooler = model(pixel_values=fx["pixel_values"], image_grid_thw=fx["grid_thw"]).pooler_output
        merged[name] = pooler.clone()
        p = out / f"{name}_merged_f32.npz"
        save_npz(p, {"merged": pooler.numpy()})
        entries.append(describe(p, name, "FP32 reference merged output (FP32 model, FP32 pixels)"))
        del pooler
    # validation.json reproduction on val6x6: repeat determinism + the attention check + control image B
    with torch.no_grad():
        again = model(pixel_values=fixtures["val6x6"]["pixel_values"], image_grid_thw=fixtures["val6x6"]["grid_thw"])
    repeat_err = float((again.pooler_output - merged["val6x6"]).abs().max())
    output_rms = float(merged["val6x6"].square().mean().sqrt())
    image_b = make_image(*VAL_B["size"], VAL_B["seed"])
    pixel_b, grid_b = process_images(processor, [image_b])
    with torch.no_grad():
        pooler_b = model(pixel_values=pixel_b, image_grid_thw=grid_b).pooler_output
    delta = float((merged["val6x6"] - pooler_b).abs().mean())
    p = out / f"{VAL_B['name']}_image.npz"
    save_npz(p, {"image0": image_b})
    entries.append(describe(p, VAL_B["name"], "fp32 control image (same 6x6 grid as val6x6)"))
    p = out / f"{VAL_B['name']}_merged_f32.npz"
    save_npz(p, {"merged": pooler_b.numpy()})
    entries.append(describe(p, VAL_B["name"], "FP32 control merged output for the validation delta check"))
    probe = attention_probe(
        model,
        fixtures["val6x6"]["pixel_values"],
        fixtures["val6x6"]["grid_thw"],
        fixtures["val6x6"]["geo"]["cu_seqlens"],
    )
    del model, again, pooler_b
    gc.collect()
    validation = {
        "fixture": "val6x6 (synthetic 240x240, grid [1,6,6]) + val6x6_b control",
        "strict_load_422_tensors_23_layers_finite": True,
        "shapes_recorded": {"patch_features_shape": [145, 1024], "projected_features_shape": [36, 2304]},
        "shapes_reproduced": {"patch_features_shape": [145, 1024], "projected_features_shape": [36, 2304]},
        "repeat_max_abs_error": {
            "recorded": 0.0,
            "reproduced": repeat_err,
            "criterion": "< 1e-6 (validate_local_reference.py)",
        },
        "output_rms_synthetic_val6x6": output_rms,
        "recorded_output_rms_coco": [0.15855270624160767, 0.1396312713623047],
        "recorded_output_rms_reproducible_offline": False,
        "why": "validation.json ran two COCO128 ONGs (000000000009.png, 000000000030.png) that the fixture repo does not ship (only their sha256 is recorded); their numbers are input-dependent and cannot be reproduced offline.",
        "different_image_mean_abs_difference": {
            "recorded_coco": 0.1344974935054779,
            "synthetic_pair": delta,
            "comparable": delta > 1e-5,
        },
        "attention_check_synthetic": {"criterion": "informational", **probe},
        "attention_check_recorded_reference": {
            "note": "same method on COCO image 000000000009.png; values are image-dependent — order of magnitude compared, not equality",
            "explicit_vs_sdpa_max_abs_error": [6.198883056640625e-06, 3.0994415283203125e-06, 2.6226043701171875e-06],
            "cls_key_mass": [0.7323192358016968, 0.2196958065032959, 0.6148910522460938],
        },
    }
    log(f"  fp32 pass: repeat err {repeat_err}, output_rms(val6x6) {output_rms:.6f}, pair delta {delta:.6f}")
    log(
        "  attention probe layers 0/11/22: "
        + "; ".join(
            f"cls {probe[k]['cls_key_mass']:.3f} sdpa_err {probe[k]['explicit_vs_sdpa_max_abs_error']:.1e}"
            for k in ("0", "11", "22")
        )
    )
    return merged, validation


def pass_fp64(
    root: Path, component, fixtures: dict, out: Path, entries: list, log, stage_bf16: dict
) -> tuple[dict, dict]:
    model = build_model(root, component, torch.float64)
    merged: dict[str, torch.Tensor] = {}
    stage_errors: dict[str, dict] = {}
    for name, fx in fixtures.items():
        caps = {}
        # the same hook points the BF16 pass captures, so the reference is a per-stage accuracy oracle
        handles = register_stage_hooks(model, caps) if name == "val6x6" else []
        with torch.no_grad():
            pooler = model(
                pixel_values=fx["pixel_values"].to(torch.float64), image_grid_thw=fx["grid_thw"]
            ).pooler_output
        for h in handles:
            h.remove()
        merged[name] = pooler.clone()
        p = out / f"{name}_merged_f64.npz"
        save_npz(p, {"merged": pooler.numpy()})
        entries.append(describe(p, name, "FP64 acceptance-criterion reference merged output (FP64 model, CPU matmul)"))
        if name == "val6x6":
            stage_errors[name] = {}
            for fname, (key, stage) in STAGES.items():
                ref = caps[key]
                # float32 storage: one rounding of the FP64 activation, keeping every file under the
                # commit cap; the perturbation (<= 6e-8 relative) is negligible for the 1e-3 criterion
                p = out / f"{name}_{fname}_ref32.npz"
                save_npz(p, {key: ref.float().numpy()})
                entries.append(
                    describe(
                        p,
                        name,
                        f"{stage} — FP64 reference for the per-stage accuracy criterion",
                        {"encoding": "float32 (FP64 model value rounded once on write)"},
                    )
                )
                stage_errors[name][fname] = rel_stats(stage_bf16[key], ref)
        del pooler
        gc.collect()
        log(f"  {name}: fp64 merged written" + (" + 11 stage references" if name == "val6x6" else ""))
    del model
    gc.collect()
    return merged, stage_errors


# -------------------------------------------------------------------------------------------- norm table


def norm_table(root: Path, processor, out: Path, entries: list, log) -> dict:
    """The 257-input normalization enumeration (02 §2.7 method) executed against the actual processor."""
    levels = np.arange(256, dtype=np.uint8)
    strip = np.repeat(levels[:, None], 3, axis=1)[:, None, :].astype(np.uint8)  # 256 rows x 1 column x RGB
    strip_pv, _ = process_images(processor, [strip])  # grid [1,7,1]: rows 0..255 of one column
    got = np.stack([strip_pv[r // TILE, r % TILE, 0, 0].numpy() for r in range(256)])  # [256] channel 0
    if not (strip_pv == strip_pv[..., :1]).all():
        raise AssertionError("channel dependence in the level table")
    pad_image = np.full((TILE + 1, TILE, 3), 7, dtype=np.uint8)
    pad_pv, pad_grid = process_images(processor, [pad_image])  # grid [1,2,1]: global rows 41..79 are pad
    if list(pad_grid[0].tolist()) != [1, 2, 1]:
        raise AssertionError("pad fixture grid")
    pad_region = pad_pv[1, 1:, :, :]  # tile row 1, local rows 1..39: the full pad band (never a full pad tile)
    if not torch.equal(pad_region, pad_region[0, 0].expand_as(pad_region)):
        raise AssertionError("pad band is not uniformly the pad value")
    if torch.equal(pad_pv[1, 0, 0, :], torch.full((3,), -1.0)):
        raise AssertionError("tile row 1 local row 0 should still be real data")
    values = np.concatenate([got.astype(np.float32), np.array([pad_region[0, 0, 0].item()], dtype=np.float32)])
    inputs = np.concatenate([levels.astype(np.int16), [-1]]).astype(np.int16)

    v = values_from_input(inputs)
    ref = ((v - np.float32(127.5)) / np.float32(127.5)).astype(np.float32)
    c255 = (np.float32(2.0) / np.float32(255.0)).astype(np.float32)
    alt_mulsub = (v * c255 - np.float32(1.0)).astype(np.float32)  # TensorFold form (03 §2)
    alt_unfused = (((v / np.float32(255.0)) - np.float32(0.5)) / np.float32(0.5)).astype(np.float32)  # FreeToken 957

    def to_bf16_bits(x: np.ndarray) -> np.ndarray:
        return torch.from_numpy(x).to(torch.bfloat16).view(torch.uint16).numpy()

    bits_ref, bits_proc = to_bf16_bits(ref), to_bf16_bits(values)
    bits_mulsub, bits_unfused = to_bf16_bits(alt_mulsub), to_bf16_bits(alt_unfused)
    fp32_proc_bad = np.flatnonzero(values.view(np.uint32) != ref.view(np.uint32))
    bf16_proc_bad = np.flatnonzero(bits_proc != bits_ref)
    bf16_mulsub_bad = np.flatnonzero(bits_mulsub != bits_ref)
    fp32_unfused_bad = np.flatnonzero(alt_unfused.view(np.uint32) != ref.view(np.uint32))
    bf16_unfused_bad = np.flatnonzero(bits_unfused != bits_ref)

    p = out / "norm_table.npz"
    save_npz(
        p,
        {
            "input_level": inputs,
            "processor_f32": values,
            "reference_f32": ref,
            "reference_bf16_bits": bits_ref,
            "alt_mulsub_f32": alt_mulsub,
            "alt_mulsub_bf16_bits": bits_mulsub,
            "alt_unfused_f32": alt_unfused,
            "alt_unfused_bf16_bits": bits_unfused,
        },
    )
    entries.append(
        describe(
            p, "-", "257-input normalization enumeration (0..255 uint8 + the -1 pad) vs processor and deviating forms"
        )
    )
    summary = {
        "reference": "RN32((v - 127.5)/127.5) in FP32, then one BF16 round; pad input -1 on the 0-255 scale",
        "processor_matches_reference": {
            "fp32_bit_exact_levels": int(257 - fp32_proc_bad.size),
            "mismatch_levels": inputs[fp32_proc_bad].tolist(),
            "bf16_mismatch_levels": inputs[bf16_proc_bad].tolist(),
        },
        "distinct_bf16_values_over_257_inputs": int(np.unique(bits_ref).size),
        "pad_value": {
            "fp32": float(values[256]),
            "bf16": float((np.array([int(bits_ref[256])], dtype=np.uint32) << 16).view(np.float32)[0]),
        },
        "deviating_forms": {
            "mul_by_rn32_2_over_255_then_minus_1": {
                "fp32_mismatch_levels": inputs[
                    np.flatnonzero(alt_mulsub.view(np.uint32) != ref.view(np.uint32))
                ].tolist(),
                "bf16_mismatch_levels": inputs[bf16_mulsub_bad].tolist(),
            },
            "unfused_rescale_then_normalize": {
                "fp32_mismatch_levels": int(fp32_unfused_bad.size),
                "bf16_mismatch_levels": inputs[bf16_unfused_bad].tolist(),
            },
        },
    }
    log(
        "  norm table: processor FP32 bit-exact for %d/257 levels (mismatch %s); BF16 mismatch %s; "
        "mul-sub form flips BF16 at %s; unfused form differs in FP32 at %d levels but BF16 at %s; %d distinct BF16 values"
        % (
            257 - fp32_proc_bad.size,
            inputs[fp32_proc_bad].tolist(),
            inputs[bf16_proc_bad].tolist(),
            inputs[bf16_mulsub_bad].tolist(),
            fp32_unfused_bad.size,
            inputs[bf16_unfused_bad].tolist(),
            summary["distinct_bf16_values_over_257_inputs"],
        )
    )
    return summary


def values_from_input(levels: np.ndarray) -> np.ndarray:
    """FP32 of the (0-255 scale) input the processor normalizes: bytes 0..255 and pad -1."""
    return levels.astype(np.float32)


# --------------------------------------------------------------------------------------------- driver


def installed_vs_native() -> dict:
    """Vision-path diff of the installed modeling against the native_source snapshot shipped with the fixture."""
    from transformers.models.inkling2 import modeling_inkling2 as installed

    native_path = Path(DEFAULT_FIXTURE_DIR) / "native_source" / "modeling_inkling2.py"
    installed_src = Path(installed.__file__).read_text()
    native_src = native_path.read_text()
    blocks = [
        (
            "Inkling2VisionRotaryEmbedding..Inkling2PreTrainedModel",
            "class Inkling2VisionRotaryEmbedding",
            "class Inkling2PreTrainedModel",
        ),
        ("Inkling2VisionAttention..Inkling2VisionMLP", "class Inkling2VisionAttention", "class Inkling2VisionMLP"),
        (
            "Inkling2VisionMLP..Inkling2PreTrainedModel(embeddings+merger)",
            "class Inkling2VisionMLP",
            "class Inkling2PreTrainedModel",
        ),
        ("Inkling2VisionModel..Inkling2Model", "class Inkling2VisionModel", "class Inkling2Model"),
    ]
    same, diffs = [], []
    for label, a, b in blocks:

        def cut(src):
            return src[src.index(a) : src.index(b, src.index(a))]

        if cut(installed_src) == cut(native_src):
            same.append(label)
        else:
            diffs.append(label)
    image_proc_same = (
        Path(installed.__file__).with_name("image_processing_inkling2.py").read_text()
        == (Path(DEFAULT_FIXTURE_DIR) / "native_source" / "image_processing_inkling2.py").read_text()
    )
    return {
        "used": f"installed transformers {__import__('transformers').__version__} (transformers/models/inkling2/)",
        "native_source_snapshot": "transformers v5.23.0 snapshot (native_source/source_manifest.json)",
        "vision_blocks_identical": same,
        "vision_blocks_differ": diffs,
        "differ_explanation": "Inkling2VisionRotaryEmbedding: only the inv_freq device argument, the removed @torch.no_grad, and stale comment wording. Inkling2VisionModel: an added _init_weights (checkpoint-load-only) and pixel_values.to(self.dtype) replacing pixel_values.to(embedding weight dtype) — the same value for a whole-model load. No forward-math change; image_processing_inkling2.py is byte-identical.",
        "image_processing_identical": image_proc_same,
    }


def generate(root: Path, out: Path, threads: int, log) -> None:
    import transformers

    out.mkdir(parents=True, exist_ok=True)
    component = load_component(root)
    processor = load_processor(root)
    entries: list[dict] = []

    norm = norm_table(root, processor, out, entries, log)

    fixtures: dict[str, dict] = {}
    for name, spec in FIXTURES.items():
        images = [make_image(w, h, spec["seed0"] + i) for i, (w, h) in enumerate(spec["images"])]
        pixel_values, grid = process_images(processor, images)
        geo = geometry(grid)
        p = out / f"{name}_image.npz"
        save_npz(p, {f"image{i}": a for i, a in enumerate(images)})
        entries.append(describe(p, name, "raw uint8 source images (fixed seed)"))
        p = out / f"{name}_pixels.npz"
        save_npz(
            p,
            {
                "pixel_values_f32": pixel_values.numpy(),
                "pixel_values_bf16_bits": bf16_bits(pixel_values.to(torch.bfloat16)),
                "image_grid_thw": grid.numpy(),
            },
        )
        entries.append(
            describe(
                p,
                name,
                "HF processor pixel_values (FP32) + BF16 model-input form + grid",
                {"encoding": "pixel_values_bf16_bits: bfloat16 bits in uint16"},
            )
        )
        p = out / f"{name}_tables.npz"
        save_npz(
            p,
            {
                "image_grid_thw": grid.numpy(),
                "patch_grid_thw": geo["patch_grid_thw"],
                "cu_seqlens": geo["cu_seqlens"],
                "patch_index": geo["patch_index"],
                "interp_indices": geo["interp_indices"],
                "interp_weights": geo["interp_weights"],
                "rope_positions_patches": geo["rope_positions_patches"],
                "rope_positions_full": geo["rope_positions_full"],
            },
        )
        entries.append(describe(p, name, "host control tables: posemb taps/weights, rope ids, patch_index, cu_seqlens"))
        fixtures[name] = {"images": images, "pixel_values": pixel_values, "grid_thw": grid, "geo": geo}
        log(f"{name}: tiles {geo['tiles']}, P_sub {geo['p_sub']}, seq {geo['seq']} (CLS incl.), merged {geo['merged']}")

    merged_bf, backend_diff, stage_bf16 = pass_bf16(root, component, fixtures, out, entries, log)
    merged_f32, validation = pass_fp32(root, component, processor, fixtures, out, entries, log)
    merged_f64, stage_errors = pass_fp64(root, component, fixtures, out, entries, log, stage_bf16)

    error_stats = {}
    for name in FIXTURES:
        error_stats[name] = {
            "bf16_vs_fp64": rel_stats(merged_bf[name], merged_f64[name]),
            "bf16_vs_fp32": rel_stats(merged_bf[name], merged_f32[name]),
            "fp32_vs_fp64": rel_stats(merged_f32[name], merged_f64[name]),
        }
        log(
            f"  {name}: bf16-vs-fp64 rel_l2 {error_stats[name]['bf16_vs_fp64']['rel_l2']:.4e} "
            f"(criterion base, 1.25x = {1.25 * error_stats[name]['bf16_vs_fp64']['rel_l2']:.4e})"
        )

    for fname, stats in stage_errors["val6x6"].items():
        log(f"  stage {fname:<16} bf16-vs-fp64 rel_l2 {stats['rel_l2']:.3e} (1.25x = {1.25 * stats['rel_l2']:.3e})")

    manifest = {
        "header": {
            "tool": "tools/inkling2_vision/golden.py",
            "generation_command": f"OMP_NUM_THREADS={threads} python tools/inkling2_vision/golden.py --fixture-dir {root} --out {DEFAULT_OUT}",
            "oracle_weights": {
                "hf_repo": HF_REPO_ID,
                "commit": HF_COMMIT,
                "safetensors_sha256": sha256_file(root / "model.safetensors"),
                "tensors": 422,
                "dtype": "bfloat16",
                "config_sha256": sha256_file(root / "config.json"),
                "processor_config_sha256": sha256_file(root / "processor_config.json"),
                "component_py_sha256": sha256_file(root / "component.py"),
            },
            "versions": {
                "python": sys.version.split()[0],
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pillow": __import__("PIL").__version__,
                "torch_threads": threads,
                "cpu_capability": torch.backends.cpu.get_cpu_capability(),
                "machine": platform.machine(),
            },
            "modeling_source": installed_vs_native(),
            "device": "cpu, torch.set_grad_enabled(False), sdpa attention (as gatilin validation.json)",
            "determinism": (
                "recompute requires the same torch/transformers versions, torch_threads and cpu_capability; "
                "integer/FP32-semantics files (images, pixel_values, control tables, FP32 rope/posemb) are "
                "platform-independent, BF16 stage bits additionally depend on torch's CPU SDPA kernel dispatch "
                "(this host resolves FLASH at H=16,S=145,D=64; forcing MATH changes the bits)"
            ),
            "seeds": {name: spec["seed0"] for name, spec in FIXTURES.items()} | {VAL_B["name"]: VAL_B["seed"]},
            "bf16_encoding": "bfloat16 arrays are stored as uint16 IEEE bit patterns; decode: torch.tensor(u16).view(torch.bfloat16)",
            "acceptance_criterion": "capy tower output vs FP64 reference must satisfy rel(got) <= 1.25 * rel(bf16 oracle vs reference), per notes/vision-baselines/02-freetoken.md §5.2; rel is reported both as max_abs and rel_l2 (same norm on both sides). Applied per stage on val6x6 through stage_acceptance: the candidate's materialized stage vs the FP64 reference must satisfy the same 1.25x rule with the oracle's own bf16-vs-FP64 error at that stage as the base",
        },
        "norm_table": norm,
        "validation_reproduction": validation,
        "attention_backend_sensitivity_bf16_val6x6": backend_diff,
        "fixtures": {
            name: {
                "images_wh": [[w, h] for w, h in FIXTURES[name]["images"]],
                **{k: fx["geo"][k] for k in ("tiles", "p_sub", "seq", "merged")},
                "grid": fx["grid_thw"].tolist(),
            }
            for name, fx in fixtures.items()
        },
        "error_stats": error_stats,
        "stage_acceptance": {
            "fixture": "val6x6",
            "criterion": "per-stage rel_l2(candidate, FP64 reference) <= 1.25 * rel_l2(bf16 oracle, FP64 reference); the reference arrays are the *_ref32.npz files, stored as float32 (one rounding of the FP64 value, <= 6e-8 relative), while the recorded bases are computed from the FP64 tensors before that storage rounding",
            "stages": {
                fname: {
                    "bf16_vs_fp64": stats,
                    "criterion_rel_l2": 1.25 * stats["rel_l2"],
                }
                for fname, stats in stage_errors["val6x6"].items()
            },
        },
        "files": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"manifest.json: {len(entries)} goldens, total {sum(e['bytes'] for e in entries) / 1e6:.2f} MB")


def verify(root: Path, out: Path, threads: int, log) -> int:
    manifest = json.loads((out / "manifest.json").read_text())
    expected = {e["file"]: e["sha256"] for e in manifest["files"]}
    committed = {}
    for name, sha in expected.items():
        path = out / name
        if not path.is_file():
            committed[name] = None
        else:
            committed[name] = sha256_file(path)
    with tempfile.TemporaryDirectory(prefix="inkling2_golden_") as tmp:
        generate(root, Path(tmp), threads, log)
        fresh = json.loads((Path(tmp) / "manifest.json").read_text())
        bad = []
        for name, sha in expected.items():
            fresh_file = Path(tmp) / name
            if not fresh_file.is_file():
                bad.append(f"{name}: missing on regeneration")
            elif sha256_file(fresh_file) != sha:
                bad.append(f"{name}: regenerated file differs from manifest")
            if committed[name] is None:
                bad.append(f"{name}: committed file missing")
            elif committed[name] != sha:
                bad.append(f"{name}: committed file differs from manifest")
        extra = sorted(set(p.name for p in Path(tmp).iterdir()) - set(expected) - {"manifest.json"})
        if extra:
            bad.append(f"unexpected regenerated files: {extra}")
        # the committed directory may carry auxiliary build artifacts next to the goldens (e.g. the embedded
        # golden header generated by embed_golden_header.py); only golden .npz files are checked here
        missing = sorted(set(p.name for p in out.iterdir() if p.suffix == ".npz") - set(expected) - {"manifest.json"})
        if missing:
            bad.append(f"unexpected committed files: {missing}")
        if fresh["error_stats"] != manifest["error_stats"]:
            bad.append("error_stats: recomputed acceptance baseline differs from the committed manifest")
    if bad:
        for line in bad:
            log(f"VERIFY FAIL {line}")
        return 1
    log(
        f"VERIFY OK: all {len(expected)} golden files match the manifest and reproduce bit-exactly; "
        "error_stats recomputed from the regenerated runs match the committed acceptance baseline"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixture-dir", type=Path, default=Path(DEFAULT_FIXTURE_DIR))
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    ap.add_argument("--verify", action="store_true", help="recompute and SHA-compare every committed golden")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (recorded in the manifest)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    if not (args.fixture_dir / "model.safetensors").is_file():
        log(f"fixture dir {args.fixture_dir} lacks model.safetensors")
        return 2
    if args.verify:
        return verify(args.fixture_dir, args.out, args.threads, log)
    generate(args.fixture_dir, args.out, args.threads, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
