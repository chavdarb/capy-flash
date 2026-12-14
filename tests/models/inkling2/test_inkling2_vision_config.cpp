// Inkling 2 Vision config (models/inkling2/config.h), host only.
//
// 1. The released checkpoint's vision_config as the converter stores it in the artifact's `vision`
//    component (the contract members only, the real mlp_ratio 4.0 written as the integer the engine
//    reads): every VisionConfig member, the geometry it derives, and the RoPE base of a tower whose
//    checkpoint carries no rope_parameters. The synthetic reference checkpoint's tower
//    (tools/ref_ink/synthetic.py), a shallower tower of the same registered head geometry, parses
//    as well.
// 2. Rejections: unknown and missing members, a foreign model_type, an mlp_ratio that is not a
//    positive integer, an attention geometry other than the registered 16 heads of width 64, a
//    projector with biases, a temporal patch size other than the single-frame constant, and a
//    LayerNorm epsilon that is not a positive finite real.
// 3. rope_parameters: an explicit theta, the axial rope type, and the tower's default of a member
//    that carries neither; refusals of a theta or a type this implementation does not run.
// 4. parse_config: the component is read only with --vision, its text_hidden_size is checked
//    against the Text component's hidden_size, a text-only artifact refuses --vision by name, and
//    an unknown loading purpose is refused before either of them.

#include "artifact/fixture.h"
#include "models/inkling2/config.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

// A member that is no finite real number. The JSON text `1e400` never reaches the parser (the
// parser rejects the number overflow), so the same overflowed double goes into the config itself.
Json nonfinite() { return std::numeric_limits<double>::infinity(); }

// The Text component as the converter stores it: the released checkpoint's text_config (fixture
// config_real.json, the one ninfer_inkling2_config_test reads) plus the Text architecture. Its
// hidden size 2304 is the one the tower's text_hidden_size must equal.
Json text_component() {
    std::ifstream stream(std::string(NINFER_SOURCE_DIR "/tests/models/inkling2/config_real.json"));
    if (!stream) { throw std::runtime_error("cannot read config_real.json"); }
    auto text             = Json::parse(stream).at("text_config");
    text["architectures"] = Json::array({"Inkling2LoopForCausalLM"});
    return text;
}

// The released checkpoint's vision_config (the 13 members of its config.json) exactly as the
// converter stores it in the `vision` component: those 13 and nothing else, with mlp_ratio as the
// integer it writes, and no rope_parameters because the checkpoint carries none.
Json vision_component() {
    return {{"model_type", "inkling2_vision"},
            {"text_hidden_size", 2304},
            {"temporal_patch_size", 2},
            {"native_patch_size", 20},
            {"adapter_merge_size", 2},
            {"projection_hidden_dim", 4096},
            {"projector_bias", false},
            {"hidden_size", 1024},
            {"num_hidden_layers", 23},
            {"num_attention_heads", 16},
            {"mlp_ratio", 4},
            {"posemb_grid_size", 32},
            {"layer_norm_eps", 1e-5}};
}

// A refusal whose message names the member or the reason: these strings are what a user of `ninfer`
// reads at startup.
template <class Fn>
void refuses_with(Fn&& fn, const char* label, std::string_view named) {
    try {
        fn();
    } catch (const artifact::ArtifactError& error) {
        const std::string_view message = error.what();
        if (message.find(named) == std::string_view::npos) {
            throw std::runtime_error(std::string(label) + " does not name \"" + std::string(named) +
                                     "\": " + std::string(message));
        }
        std::cout << label << ": " << message << '\n';
        return;
    }
    throw std::runtime_error(std::string(label) + ": nothing was refused");
}

void released() {
    const auto v = inkling2::parse_vision_config(vision_component());
    require(v.depth == 23 && v.hidden_size == 1024 && v.num_heads == 16 && v.mlp_ratio == 4,
            "the tower's depth and width");
    require(v.hidden_size / v.num_heads == 64, "head_dim 64, the whole rotated width");
    require(std::uint64_t(v.hidden_size) * v.mlp_ratio == 4096, "the MLP's intermediate width");
    require(v.patch_size == 20 && v.merge_size == 2 && v.temporal_patch_size == 2, "the patches");
    require(v.posemb_grid_size == 32 && v.projection_hidden == 4096 && v.text_hidden_size == 2304,
            "the position grid and the adapter widths");
    require(v.layer_norm_eps == 1e-5F, "the LayerNorm epsilon");
    require(v.rope_theta == 10000.0F, "the RoPE base of a checkpoint with no rope_parameters");
    // The widths the component's bindings are stacked at, on the released tower's own shapes: one
    // frame's patch vector (3 channels of patch_size by patch_size), the position table's rows, and
    // the merger's input, the merge_size by merge_size tiles the adapter concatenates.
    require(3 * std::uint64_t(v.patch_size) * v.patch_size == 1200, "the patch vector width");
    require(std::uint64_t(v.posemb_grid_size) * v.posemb_grid_size == 1024, "the position rows");
    require(std::uint64_t(v.merge_size) * v.merge_size * v.hidden_size == v.projection_hidden,
            "the merger's input width, equal to the projector width on the released tower");

    // The tower of the synthetic reference checkpoint (tools/ref_ink/synthetic.py): its defaults
    // are the registered geometry of 16 heads of hidden_size 1024, and a shallower tower than the
    // released one with a smaller position grid and projector width.
    auto tiny                     = vision_component();
    tiny["num_hidden_layers"]     = 2;
    tiny["posemb_grid_size"]      = 8;
    tiny["projection_hidden_dim"] = 512;
    const auto t                  = inkling2::parse_vision_config(tiny);
    require(t.depth == 2 && t.hidden_size == 1024 && t.num_heads == 16 && t.posemb_grid_size == 8,
            "the synthetic tower");
    require(t.hidden_size / t.num_heads == 64 && t.projection_hidden == 512,
            "the registered head geometry at the synthetic widths");

    // The reference config's own default for the projector: an artifact may leave the member out,
    // which is the same bias-free projector.
    auto silent = vision_component();
    silent.erase("projector_bias");
    require(inkling2::parse_vision_config(silent).text_hidden_size == 2304,
            "the absent projector_bias is the bias-free projector");
}

void rejections() {
    const auto base   = vision_component();
    const auto broken = [&](auto edit, const char* message) {
        auto value = base;
        edit(value);
        rejects([&] { (void)inkling2::parse_vision_config(value); }, message);
    };
    const auto named = [&](auto edit, const char* label, std::string_view text) {
        auto value = base;
        edit(value);
        refuses_with([&] { (void)inkling2::parse_vision_config(value); }, label, text);
    };

    broken([](Json& v) { v["rope_scaling"] = Json::object(); }, "unknown member accepted");
    named([](Json& v) { v["extra"] = 1; }, "unknown member", "unknown member extra");
    named([](Json& v) { v.erase("mlp_ratio"); }, "missing member", "missing mlp_ratio");
    broken([](Json& v) { v.erase("text_hidden_size"); }, "missing text_hidden_size accepted");
    broken([](Json& v) { v.erase("layer_norm_eps"); }, "missing layer_norm_eps accepted");
    named([](Json& v) { v["model_type"] = "clip_vision"; }, "foreign model_type",
          "inkling2_vision");
    broken([](Json& v) { v["model_type"] = "inkling2_loop_text"; }, "the Text model_type accepted");

    // The integer contract: the checkpoint writes the real 4.0, the converter stores the integer.
    named([](Json& v) { v["mlp_ratio"] = 4.0; }, "real mlp_ratio", "mlp_ratio");
    named([](Json& v) { v["mlp_ratio"] = 0; }, "zero mlp_ratio", "mlp_ratio");
    named([](Json& v) { v["mlp_ratio"] = -1; }, "negative mlp_ratio", "mlp_ratio");
    broken([](Json& v) { v["mlp_ratio"] = "4"; }, "string mlp_ratio accepted");
    broken([](Json& v) { v["num_attention_heads"] = 0; }, "zero heads accepted");
    broken([](Json& v) { v["num_hidden_layers"] = 0; }, "zero depth accepted");

    // The registered attention geometry: an exact division, the 64-wide head the axial RoPE turns
    // whole, and the 16 heads the registered attention and RoPE kernels are built for.
    named([](Json& v) { v["hidden_size"] = 1025; }, "indivisible hidden size", "multiple");
    named(
        [](Json& v) {
            v["hidden_size"]         = 256;
            v["num_attention_heads"] = 8;
        },
        "head_dim 32", "head_dim must be 64");
    named(
        [](Json& v) {
            v["hidden_size"]         = 1920;
            v["num_attention_heads"] = 32;
        },
        "head_dim 60", "head_dim must be 64");
    named(
        [](Json& v) {
            v["hidden_size"]         = 512;
            v["num_attention_heads"] = 8;
        },
        "head count 8", "16 attention heads");

    // The bias-free projector, and the constant of the single-frame path.
    named([](Json& v) { v["projector_bias"] = true; }, "projector with biases", "projector_bias");
    named([](Json& v) { v["projector_bias"] = 0; }, "integer projector_bias", "projector_bias");
    named([](Json& v) { v["projector_bias"] = "yes"; }, "non-boolean projector_bias",
          "projector_bias");
    named([](Json& v) { v["temporal_patch_size"] = 1; }, "single-patch temporal size",
          "temporal_patch_size");
    named([](Json& v) { v["temporal_patch_size"] = 3; }, "a multi-frame temporal size",
          "temporal_patch_size");
    broken([](Json& v) { v["temporal_patch_size"] = 2.0; }, "real temporal_patch_size accepted");

    // The LayerNorm epsilon is a positive real FP32 value.
    named([](Json& v) { v["layer_norm_eps"] = 0; }, "zero LayerNorm epsilon", "layer_norm_eps");
    named([](Json& v) { v["layer_norm_eps"] = nonfinite(); }, "non-finite LayerNorm epsilon",
          "layer_norm_eps");
    broken([](Json& v) { v["layer_norm_eps"] = -1e-5; }, "negative LayerNorm epsilon accepted");
    broken([](Json& v) { v["layer_norm_eps"] = "1e-5"; }, "string LayerNorm epsilon accepted");
    broken([](Json& v) { v["layer_norm_eps"] = Json::object(); }, "object epsilon accepted");
}

// The tower of the released checkpoint, read with one rope_parameters member.
float rope_base(const Json& rope) {
    auto value               = vision_component();
    value["rope_parameters"] = rope;
    return inkling2::parse_vision_config(value).rope_theta;
}

void rope_parameters() {
    require(rope_base({{"rope_theta", 50000.0}, {"rope_type", "axial"}}) == 50000.0F,
            "an explicit RoPE base");
    require(rope_base({{"rope_theta", 10000.0}}) == 10000.0F, "a base without the rope type");
    require(rope_base({{"rope_type", "axial"}}) == 10000.0F,
            "the default base of a type-only member");
    require(rope_base(Json::object()) == 10000.0F, "the default base of an empty member");

    const auto broken = [&](Json rope, const char* message) {
        rejects([&] { (void)rope_base(rope); }, message);
    };
    broken({{"rope_theta", 0.0}}, "zero RoPE base accepted");
    broken({{"rope_theta", -10000.0}}, "negative RoPE base accepted");
    broken({{"rope_theta", nonfinite()}}, "non-finite RoPE base accepted");
    broken({{"rope_theta", "10000"}}, "string RoPE base accepted");
    broken({{"rope_type", "mrope"}}, "a non-axial rope type accepted");
    broken({{"rope_theta", 10000.0}, {"alpha_factor", 2.0}},
           "unknown rope_parameters member accepted");
    refuses_with([] { (void)rope_base(10000.0); }, "rope_parameters that is no object",
                 "rope_parameters must be an object");
}

void components() {
    artifact::Directory text_only;
    text_only.components["text"].config = text_component();
    require(inkling2::is_inkling2(text_only), "the Text component is recognized");
    const auto plain = inkling2::parse_config(text_only, {});
    require(!plain.vision && plain.text.hidden_size == 2304, "a text-only artifact has no tower");
    refuses_with([&] { (void)inkling2::parse_config(text_only, {.vision = true}); },
                 "--vision without the vision component", "include the vision component");
    // The loading purpose is refused before any component is looked for, so the two refusals of a
    // text-only artifact asked for --vision do not compete: the purpose names itself.
    const LoadOptions unknown{.purpose = static_cast<EnginePurpose>(2), .vision = true};
    refuses_with([&] { (void)inkling2::parse_config(text_only, unknown); },
                 "an unknown loading purpose with --vision", "unknown loading purpose");

    artifact::Directory tower         = text_only;
    tower.components["vision"].config = vision_component();
    require(inkling2::is_inkling2(tower), "the component set is still Inkling 2");
    const auto loaded = inkling2::parse_config(tower, {.vision = true});
    require(loaded.vision && loaded.vision->depth == 23 && loaded.vision->hidden_size == 1024 &&
                loaded.vision->num_heads == 16 && loaded.vision->rope_theta == 10000.0F,
            "--vision fills Config::vision from the component");
    require(loaded.vision->text_hidden_size == loaded.text.hidden_size,
            "the tower projects to the Text component's width");

    // The component is read only with --vision: a text-only start of the same artifact is
    // unchanged, even when the tower's own config names a model this implementation does not run.
    require(!inkling2::parse_config(tower, {}).vision, "the component is read only with --vision");
    artifact::Directory foreign                       = tower;
    foreign.components["vision"].config["model_type"] = "clip_vision";
    require(!inkling2::parse_config(foreign, {}).vision,
            "a foreign tower is not read without --vision");
    rejects([&] { (void)inkling2::parse_config(foreign, {.vision = true}); },
            "a foreign vision model_type accepted");

    // text_hidden_size is checked where both widths are known: parse_vision_config knows its own.
    artifact::Directory mismatched                             = tower;
    mismatched.components["vision"].config["text_hidden_size"] = 2300;
    refuses_with([&] { (void)inkling2::parse_config(mismatched, {.vision = true}); },
                 "a tower of another Text width", "text_hidden_size must be the Text component's");

    // The component path keeps the tower's own rejections.
    const auto broken = [&](auto edit, const char* label) {
        artifact::Directory drafted = tower;
        edit(drafted.components["vision"].config);
        rejects([&] { (void)inkling2::parse_config(drafted, {.vision = true}); }, label);
    };
    broken([](Json& v) { v["mlp_ratio"] = 4.0; }, "a real mlp_ratio accepted from the component");
    broken(
        [](Json& v) {
            v["hidden_size"]         = 256;
            v["num_attention_heads"] = 8;
        },
        "head_dim 32 accepted from the component");
    broken([](Json& v) { v["projector_bias"] = true; },
           "a biased projector accepted from the component");
}

} // namespace

int main() {
    try {
        released();
        rejections();
        rope_parameters();
        components();
        std::cout << "OK inkling2 vision config\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
