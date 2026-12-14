"""The Inkling 2 vision component: contract names, verbatim BF16 words, and the image processor resource."""

from __future__ import annotations

import json
import math

import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.reader import Artifact
from tools.convert.inkling2 import build_model, vision_config
from tools.convert.inkling2_recipes import inkling2_mini
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

H, NH, NKV, D, DR, EXTENT = 32, 2, 1, 16, 8, 4
TAPS, VOCAB, UNPADDED, EXPERTS, MOE_IR = 2, 8, 6, 2, 32
VISION = {
    "model_type": "inkling2_vision",
    "text_hidden_size": H,
    "temporal_patch_size": 2,
    "native_patch_size": 2,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 16,
    "projector_bias": False,
    "hidden_size": H,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "mlp_ratio": 4.0,
    "posemb_grid_size": 2,
    "layer_norm_eps": 1e-05,
}
PROCESSOR = {
    "image_processor": {
        "image_processor_type": "Inkling2ImageProcessor",
        "do_convert_rgb": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "size": {"height": 8, "width": 8},
    },
    "image_token": "<|image|>",
    "processor_class": "Inkling2Processor",
}
# What a config.json re-saved by transformers adds to the tower's own members. The engine reads none
# of them and refuses a member it does not know, so the converter stores only its contract; a member
# that names the tower's mathematics (num_channels, hidden_act, intermediate_size) or spells a stored
# member upstream's way (patch_size, spatial_merge_size) is refused when its value disagrees, and
# rope_parameters is stored only when it is an object.
UPSTREAM = {
    "num_channels": 3,
    "hidden_act": "gelu",
    "intermediate_size": H * 4,
    "attention_dropout": 0.0,
    "layer_scale_init_value": 1.0,
    "initializer_range": 0.02,
    "rope_parameters": None,
    "patch_size": VISION["native_patch_size"],
    "spatial_merge_size": VISION["adapter_merge_size"],
}


def _config(**text_overrides):
    text = {
        "model_type": "inkling2_loop_text",
        "hidden_size": H,
        "num_hidden_layers": 1,
        "vocab_size": VOCAB,
        "unpadded_vocab_size": UNPADDED,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": D,
        "d_rel": DR,
        "rel_extent": EXTENT,
        "sliding_window_size": 4,
        "sconv_kernel_size": TAPS,
        "n_routed_experts": EXPERTS,
        "intermediate_size": MOE_IR,
        "loop_config": {"core_start": 1, "core_end": 1, "gate_rank": 8},
    }
    text.update(text_overrides)
    return {"architectures": ["Inkling2LoopForCausalLM"], "text_config": text, "vision_config": dict(VISION)}


def _words(name, *shape):
    """A BF16 tensor whose words differ for every name, so a mix-up cannot pass."""
    offset = 1 + sum(ord(character) for character in name) % 97
    values = ((torch.arange(math.prod(shape), dtype=torch.float32) + offset) % 199 - 99) / 4
    return values.to(torch.bfloat16).reshape(shape).contiguous()


def _bytes(values):
    return values.reshape(-1).contiguous().view(torch.uint16).numpy().tobytes()


def _text_tensors():
    sp, q, kv = "model.llm.layers.0.", NH * D, NKV * D
    tensors = {
        "model.llm.embed.weight": _words("embed", VOCAB, H),
        "model.llm.embed_norm.weight": _words("embed_norm", H),
        "model.llm.norm.weight": _words("norm", H),
        "model.llm.unembed.weight": _words("unembed", VOCAB, H),
        sp + "attn_norm.weight": _words("attn_norm", H),
        sp + "attn.wq_du.weight": _words("wq", q, H),
        sp + "attn.gate_attn.weight": _words("gate", q, H),
        sp + "attn.wr_du.weight": _words("relative", NH * DR, H),
        sp + "attn.attn_sink_proj.weight": _words("sink", NH, H),
        sp + "attn.wk_dv.weight": _words("key", kv, H),
        sp + "attn.wv_dv.weight": _words("value", kv, H),
        sp + "attn.wo_ud.weight": _words("output", H, q),
        sp + "attn.q_l2_clip.scale": _words("q_scale", NH, D),
        sp + "attn.rel_l2_clip.scale": _words("relative_scale", NH, DR),
        sp + "attn.rel_logits_proj.proj": _words("relative_profile", DR, EXTENT),
        sp + "mlp_norm.weight": _words("mlp_norm", H),
        sp + "mlp.gate.weight": torch.ones(EXPERTS, H),
        sp + "mlp.gate.bias": torch.ones(EXPERTS),
    }
    for role in ("k", "v"):
        tensors[f"{sp}attn.{role}_sconv.weight"] = torch.ones(kv, 1, TAPS)
    for name in ("attn_sconv.weight", "mlp_sconv.weight"):
        tensors[sp + name] = torch.ones(H, 1, TAPS)
    for name in ("attn_res.mlp_queries.0", "attn_res.output_query"):
        tensors["model.llm." + name] = torch.ones(H)
    experts = sp + "mlp.experts."
    tensors[experts + "w13_weight"] = torch.zeros(EXPERTS, 2 * MOE_IR, H, dtype=torch.float8_e4m3fn)
    tensors[experts + "w13_weight_scale"] = torch.full((EXPERTS, 2 * MOE_IR, H // 32), 127, dtype=torch.uint8)
    tensors[experts + "w2_weight"] = torch.zeros(EXPERTS, H, MOE_IR, dtype=torch.float8_e4m3fn)
    tensors[experts + "w2_weight_scale"] = torch.full((EXPERTS, H, MOE_IR // 32), 127, dtype=torch.uint8)
    return tensors


def _tower(vision):
    """The checkpoint's own model.visual.* names and shapes for one vision config."""
    h, patch, merge = vision["hidden_size"], vision["native_patch_size"], vision["adapter_merge_size"]
    grid, width = vision["posemb_grid_size"], vision["projection_hidden_dim"]
    f = h * int(vision["mlp_ratio"])
    embeddings = "model.visual.backbone.embeddings."
    tensors = {
        embeddings + "patch_embedding.weight": _words("patch", h, 3 * patch * patch),
        embeddings + "position_embedding": _words("position", grid * grid, h),
        embeddings + "class_embedding": _words("class", h),
        embeddings + "cls_position_embedding": _words("cls_position", h),
        "model.visual.backbone.ln_pre.weight": _words("pre_norm_weight", h),
        "model.visual.backbone.ln_pre.bias": _words("pre_norm_bias", h),
    }
    for layer in range(vision["num_hidden_layers"]):
        sp = f"model.visual.backbone.layers.{layer}."
        for norm in ("ln_1", "ln_2"):
            tensors[f"{sp}{norm}.weight"] = _words(f"{norm}_weight_{layer}", h)
            tensors[f"{sp}{norm}.bias"] = _words(f"{norm}_bias_{layer}", h)
        for field in ("q_proj", "k_proj", "v_proj", "out_proj"):
            tensors[f"{sp}self_attn.{field}.weight"] = _words(f"{field}_weight_{layer}", h, h)
            tensors[f"{sp}self_attn.{field}.bias"] = _words(f"{field}_bias_{layer}", h)
        for scale in ("ls_1", "ls_2"):
            tensors[f"{sp}{scale}.gamma"] = _words(f"{scale}_gamma_{layer}", h)
        tensors[sp + "mlp.c_fc.weight"] = _words(f"c_fc_{layer}", f, h)
        tensors[sp + "mlp.c_fc.bias"] = _words(f"c_fc_bias_{layer}", f)
        tensors[sp + "mlp.c_proj.weight"] = _words(f"c_proj_{layer}", h, f)
        tensors[sp + "mlp.c_proj.bias"] = _words(f"c_proj_bias_{layer}", h)
    tensors["model.visual.proj_in.weight"] = _words("proj_in", width, h * merge * merge)
    tensors["model.visual.proj_out.weight"] = _words("proj_out", vision["text_hidden_size"], width)
    return tensors


def _mapping(vision):
    """Stored parameter name -> checkpoint tensor name, for one vision config."""
    embeddings = "model.visual.backbone.embeddings."
    pairs = [
        ("vision/patch_embedding", embeddings + "patch_embedding.weight"),
        ("vision/position_embedding", embeddings + "position_embedding"),
        ("vision/class_embedding", embeddings + "class_embedding"),
        ("vision/cls_position_embedding", embeddings + "cls_position_embedding"),
        ("vision/pre_norm_weight", "model.visual.backbone.ln_pre.weight"),
        ("vision/pre_norm_bias", "model.visual.backbone.ln_pre.bias"),
    ]
    for layer in range(vision["num_hidden_layers"]):
        p, sp = f"vision/layers/{layer}/", f"model.visual.backbone.layers.{layer}."
        for role, field in (("norm1", "ln_1"), ("norm2", "ln_2")):
            pairs += [(p + role + "_weight", f"{sp}{field}.weight"), (p + role + "_bias", f"{sp}{field}.bias")]
        for role, field in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj"), ("output", "out_proj")):
            pairs += [
                (p + "attention/" + role, f"{sp}self_attn.{field}.weight"),
                (p + f"attention/{role}_bias", f"{sp}self_attn.{field}.bias"),
            ]
        for role, field in (("layerscale_1", "ls_1"), ("layerscale_2", "ls_2")):
            pairs.append((p + role, f"{sp}{field}.gamma"))
        pairs += [
            (p + "mlp/fc1", sp + "mlp.c_fc.weight"),
            (p + "mlp/fc1_bias", sp + "mlp.c_fc.bias"),
            (p + "mlp/fc2", sp + "mlp.c_proj.weight"),
            (p + "mlp/fc2_bias", sp + "mlp.c_proj.bias"),
        ]
    pairs += [
        ("vision/merger/fc1", "model.visual.proj_in.weight"),
        ("vision/merger/fc2", "model.visual.proj_out.weight"),
    ]
    return pairs


def _checkpoint(path, config, tensors, *, processor=True):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(tensors, path / "model.safetensors")
    (path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {str(i): i for i in range(UNPADDED)}}}))
    for role in ("tokenizer_config.json", "generation_config.json"):
        (path / role).write_text("{}")
    (path / "chat_template.jinja").write_text("{{ messages }}")
    if processor:
        (path / "processor_config.json").write_text(json.dumps(PROCESSOR))
    return SafetensorsSource(path)


def _tower_model(tmp_path, name="source", config=None, *, components=("text", "vision"), overrides=None):
    """One model of a checkpoint holding the tower (and the text weights it needs)."""
    config = _config() if config is None else config
    tensors = {**_text_tensors(), **_tower(config["vision_config"])}
    with _checkpoint(tmp_path / name, config, tensors) as source:
        return build_model(source, components=components, resource_overrides=overrides)


def test_vision_stores_the_tower_under_the_contract_names(tmp_path):
    model = _tower_model(tmp_path)
    stored = {name for name in model.parameters if name.startswith("vision/")}
    assert stored == {name for name, _ in _mapping(VISION)}
    assert all("/qkv" not in name for name in stored)  # query, key and value stay three parameters
    for name, original in _mapping(VISION):
        parameter = model.parameters[name]
        assert parameter.direct_format == "bf16" and parameter.residency == "vision"
        assert parameter.source.label.endswith(f":{original}[0:{math.prod(parameter.shape)}]")
        assert _bytes(parameter.source.values()) == _bytes(_tower(VISION)[original]), name


def test_vision_shapes_follow_the_tower_config(tmp_path):
    model = _tower_model(tmp_path)
    patch, merge, width = VISION["native_patch_size"], VISION["adapter_merge_size"], VISION["projection_hidden_dim"]
    assert model.parameters["vision/patch_embedding"].shape == (H, 3 * patch * patch)
    assert model.parameters["vision/position_embedding"].shape == (VISION["posemb_grid_size"] ** 2, H)
    assert model.parameters["vision/layers/0/mlp/fc1"].shape == (H * 4, H)
    assert model.parameters["vision/layers/0/mlp/fc2_bias"].shape == (H,)
    assert model.parameters["vision/merger/fc1"].shape == (width, H * merge * merge)
    assert model.parameters["vision/merger/fc2"].shape == (H, width)


def test_conversion_writes_the_stored_words_without_fusion(tmp_path):
    config = _config()
    source_dir = tmp_path / "source"
    with _checkpoint(source_dir, config, {**_text_tensors(), **_tower(config["vision_config"])}) as source:
        model = build_model(source, components=("text", "vision"))
        recipe = Recipe(model)
        inkling2_mini(model, recipe, {"base": source})
        output = tmp_path / "inkling2.ninfer"
        convert(model, recipe, output, device="cpu", rows_per_chunk=128)
    with SafetensorsSource(source_dir) as store, Artifact(output) as artifact:
        directory = artifact.directory
        selected = set()
        for name, original in _mapping(config["vision_config"]):
            binding = directory.bindings[name]
            assert set(binding) == {"object"}, f"{name}: split across objects"
            assert binding["object"] not in selected, f"{name}: shares an object with another parameter"
            selected.add(binding["object"])
            stored = next(obj for obj in directory.objects if obj.id == binding["object"])
            assert (stored.format, stored.layout) == ("bf16", "contiguous_le_v1"), name
            assert tuple(stored.shape) == store.describe(original).shape, name
            assert artifact.read_object(binding["object"]) == _bytes(store.read_flat(original)), name
        assert len(selected) == len(_mapping(config["vision_config"]))


def test_vision_config_and_processor_resource_are_component_members(tmp_path):
    config = _config()
    config["vision_config"].update(UPSTREAM)  # the members a config.json re-saved by transformers adds
    source_dir = tmp_path / "source"
    with _checkpoint(source_dir, config, {**_text_tensors(), **_tower(VISION)}) as source:
        model = build_model(source, components=("text", "vision"))
        recipe = Recipe(model)
        inkling2_mini(model, recipe, {"base": source})
        output = tmp_path / "inkling2.ninfer"
        convert(model, recipe, output, device="cpu", rows_per_chunk=128)
    with Artifact(output) as artifact:
        directory = artifact.directory
        vision = directory.components["vision"]
        assert vision["target"] == "text"
        assert vision["config"] == {"model_type": "inkling2_vision", **VISION, "mlp_ratio": 4}
        assert type(vision["config"]["mlp_ratio"]) is int  # the engine reads an integer member
        assert vision["resources"] == {"processor_config.json": "resource/vision/processor_config.json"}
        assert json.loads(artifact.read_object("resource/vision/processor_config.json")) == PROCESSOR
        assert all(value.startswith("resource/text/") for value in directory.components["text"]["resources"].values())


def test_a_selected_processor_config_replaces_the_checkpoint_one(tmp_path):
    override = tmp_path / "processor_config.json"
    override.write_text(json.dumps({**PROCESSOR, "image_token": "<|vision|>"}))
    model = _tower_model(tmp_path, "override", overrides={"processor_config.json": override})
    stored = json.loads(model.resources["resource/vision/processor_config.json"])
    assert stored["image_token"] == "<|vision|>" and stored["image_processor"] == PROCESSOR["image_processor"]


def test_text_only_conversion_never_reads_the_tower(tmp_path):
    with _checkpoint(tmp_path / "with-tower", _config(), {**_text_tensors(), **_tower(VISION)}) as source:
        text_only = build_model(source, components=("text",))
        assert set(text_only.components) == {"text"}
        assert not [name for name in text_only.parameters if name.startswith("vision/")]
        assert not [key for key in text_only.resources if key.startswith("resource/vision/")]
    with _checkpoint(tmp_path / "without-tower", _config(), _text_tensors()) as source:
        assert not [name for name in build_model(source).parameters if name.startswith("vision/")]
        with pytest.raises(ValueError, match="no selected consumer"):
            build_model(source, resource_overrides={"processor_config.json": tmp_path / "selected.json"})


def test_vision_names_the_checkpoint_that_does_not_have_it(tmp_path):
    with _checkpoint(tmp_path / "no-tower", _config(), _text_tensors()) as source:
        with pytest.raises(ValueError, match=r"model\.visual"):
            build_model(source, components=("text", "vision"))
    without_config = _config()
    without_config.pop("vision_config")
    with _checkpoint(tmp_path / "no-config", without_config, {**_text_tensors(), **_tower(VISION)}) as source:
        with pytest.raises(ValueError, match="no vision_config"):
            build_model(source, components=("text", "vision"))
    tensors = {**_text_tensors(), **_tower(VISION)}
    with _checkpoint(tmp_path / "no-processor", _config(), tensors, processor=False) as source:
        with pytest.raises(ValueError, match="processor_config.json"):
            build_model(source, components=("text", "vision"))
    for label, content, message in (
        ("no-image-processor", '{"processor_class": "Inkling2Processor"}', "image_processor"),
        ("not-json", "{ not json", "JSON object"),
    ):
        with _checkpoint(tmp_path / label, _config(), tensors) as source:
            (tmp_path / label / "processor_config.json").write_text(content)
            with pytest.raises(ValueError, match=message):
                build_model(source, components=("text", "vision"))


def test_biased_projector_is_refused(tmp_path):
    promised = _config()
    promised["vision_config"]["projector_bias"] = True
    with _checkpoint(
        tmp_path / "promised", promised, {**_text_tensors(), **_tower(promised["vision_config"])}
    ) as source:
        with pytest.raises(ValueError, match="bias-free projector"):
            build_model(source, components=("text", "vision"))
    unexpected = {**_text_tensors(), **_tower(VISION)}
    unexpected["model.visual.proj_in.bias"] = _words("proj_in_bias", VISION["projection_hidden_dim"])
    with _checkpoint(tmp_path / "unexpected", _config(), unexpected) as source:
        with pytest.raises(ValueError, match="bias-free projector"):
            build_model(source, components=("text", "vision"))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"model_type": "clip_vision"}, "model_type"),
        ({"text_hidden_size": H * 2}, "text_hidden_size"),
        ({"projector_bias": "yes"}, "projector_bias"),
        ({"projector_bias": True}, "bias-free projector"),
        ({"posemb_grid_size": 0}, "posemb_grid_size"),
        ({"hidden_size": H + 1}, "multiple of the attention heads"),
        ({"mlp_ratio": 4.5}, "mlp_ratio"),
        ({"layer_norm_eps": 0}, "layer_norm_eps"),
        ({"layer_norm_eps": -1}, "layer_norm_eps"),
        ({"layer_norm_eps": "1e-5"}, "layer_norm_eps"),
        ({"num_channels": 4}, "num_channels"),
        ({"hidden_act": "gelu_new"}, "hidden_act"),
        ({"intermediate_size": H * 4 + 1}, "intermediate_size"),
        ({"patch_size": 3}, "patch_size"),
        ({"spatial_merge_size": 3}, "spatial_merge_size"),
        ({"rope_scaling": {"rope_type": "axial"}}, "rope_scaling"),
        ({"rope_parameters": "axial"}, "rope_parameters"),
    ],
)
def test_vision_config_refuses_a_tower_it_cannot_store(change, message):
    config = _config()
    config["vision_config"].update(change)
    with pytest.raises(ValueError, match=message):
        vision_config(config, config["text_config"])


def test_vision_config_refuses_a_layer_norm_epsilon_it_does_not_read():
    config = _config()
    config["vision_config"].pop("layer_norm_eps")
    with pytest.raises(ValueError, match="layer_norm_eps"):
        vision_config(config, config["text_config"])


def test_a_re_saved_checkpoint_config_stores_only_the_engine_contract():
    """The 13 members the engine reads, with the upstream members a re-saved config adds dropped."""
    config = _config()
    config["vision_config"].update(UPSTREAM)
    stored = vision_config(config, config["text_config"])
    assert stored == {**VISION, "mlp_ratio": 4}  # dict equality: the same keys, so no extra member
    assert set(stored) == set(VISION)
    assert type(stored["mlp_ratio"]) is int
    assert type(stored["layer_norm_eps"]) is float  # the checkpoint's own real value


def test_a_rope_parameters_object_survives_the_stored_config():
    config = _config()
    config["vision_config"].update({**UPSTREAM, "rope_parameters": {"rope_theta": 50000.0}})
    stored = vision_config(config, config["text_config"])
    assert stored["rope_parameters"] == {"rope_theta": 50000.0}
    assert set(stored) == set(VISION) | {"rope_parameters"}
