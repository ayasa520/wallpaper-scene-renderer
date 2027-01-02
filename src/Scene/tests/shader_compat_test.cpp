#include "WPShaderParser.hpp"
#include "WPTextLayer.hpp"
#include "Fs/CBinaryStream.h"
#include "Fs/MemBinaryStream.h"
#include "Fs/VFS.h"
#include "Scene/LightingV1.hpp"
#include "Scene/SceneLight.hpp"
#include "Scene/ImageCard.hpp"
#include "Scene/SceneCamera.h"
#include "Scene/SceneModelData.h"
#include "Scene/SceneNode.h"
#include "Scene/ShadowAtlas.hpp"
#include "Scene/SpriteCoverage.hpp"
#include "Vulkan/Shader.hpp"
#include "SceneParser/BuiltinImageShaders.hpp"
#include "SceneParser/BuiltinPrograms.hpp"
#include "SceneParser/BuiltinClassicShaders.hpp"
#include "SceneParser/WPSceneParserShared.hpp"
#include "wpscene/WPMaterial.h"
#include "Fs/SharedAssetsFs.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

struct TestHeaders : fs::Fs {
    std::map<std::string, std::string, std::less<>> headers;

    bool Contains(std::string_view path) const override { return headers.contains(path); }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        const auto& text = headers.at(std::string(path));
        return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(text.begin(), text.end()));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view) override { return {}; }
};

struct StaleCache : fs::Fs {
    struct Record : fs::CBinaryStream<fs::IBinaryStreamW> {
        Record() : CBinaryStream("shader-test", std::tmpfile()) {}
    };

    std::map<std::string, std::shared_ptr<Record>, std::less<>> records;
    bool only_header { false };
    std::vector<std::string> rebuilds;
    bool Contains(std::string_view) const override { return true; }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        if (const auto it = records.find(path); it != records.end()) {
            auto& stream = *it->second;
            const auto length = only_header ? 9u : static_cast<usize>(stream.Size());
            std::vector<uint8_t> data(length);
            check(stream.SeekSet(0) && stream.Read(data.data(), length) == length,
                  "cannot read back cache record");
            return std::make_shared<fs::MemBinaryStream>(std::move(data));
        }
        std::string tag = path.ends_with(".wpsrc") ? "WSRC" :
                          path.ends_with(".spvs") ? "SPVS" : "WSHM";
        tag += "0000";
        tag.push_back('\0');
        return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(tag.begin(), tag.end()));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view path) override {
        rebuilds.emplace_back(path);
        return records[std::string(path)] = std::make_shared<Record>();
    }
};

const char* vertex = R"(
attribute vec3 a_Position;
void main() {
    gl_Position = vec4(a_Position, 1.0);
}
)";

std::vector<ShaderCode> compile(fs::VFS& vfs, std::string fragment, WPShaderInfo& info,
                                const LightingV1Desc* lights = nullptr,
                                std::string_view vertex_src = vertex) {
    std::array<WPShaderUnit, 2> units {{
        { ShaderType::VERTEX, std::string(vertex_src), {}, "probe.vert" },
        { ShaderType::FRAGMENT, std::move(fragment), {}, "probe.frag" },
    }};
    for (auto& unit : units) unit.src = WPShaderParser::PreShaderSrc(vfs, unit.src, &info, {});
    if (lights) check(ExpandRequireLightingV1(units.back().src, *lights), "missing lighting stage");

    std::vector<ShaderCode> codes;
    check(WPShaderParser::CompileToSpv("probe", units, codes, vfs, &info, {}),
          "shader pair did not compile");
    return codes;
}

void test_canvas_projection() {
    SceneCamera camera(1920, 1080, -2000.0f, 2000.0f);
    const Eigen::Vector3d eye(960, 540, 0);
    camera.SetExplicitView(eye, eye - Eigen::Vector3d::UnitZ(), Eigen::Vector3d::UnitY());
    camera.SetCanvasFrame(1920, 1080, 0.9f);
    camera.Update();
    const auto projection = camera.GetViewProjectionMatrix();
    constexpr float x = (2.0f / 1920.0f) * 0.9f;
    constexpr float y = (2.0f / 1080.0f) * 0.9f;
    check(projection(0, 0) == x && projection(1, 1) == y &&
              projection(0, 3) == -960.0f * x && projection(1, 3) == -540.0f * y &&
              projection(2, 2) == 0.00025f && projection(2, 3) == 0.5,
          "apply canvas zoom to the projection before composing the view in uniform precision");
    SceneCamera linked(2, 2, -1.0f, 1.0f);
    linked.Clone(camera);
    linked.Update();
    check(linked.GetViewProjectionMatrix() == projection,
          "linked cameras must retain the same fractional scale");
    linked.SetOrthographicViewRect(-4, 4, -2, 2);
    check(linked.GetProjectionMatrix()(0, 0) == 0.25 &&
              linked.GetProjectionMatrix()(1, 1) == 0.5,
          "an explicit texture-space view must replace the previous canvas scale");
}

void test_builtin_images() {
    const auto imported = ImageCardTexCoords(256, 128, 192, 64, true);
    check(imported[0] > 0 && std::abs(imported[0] * 256 - 0.15f) < 0.0001f &&
              std::abs(imported[1] * 128 - 0.15f) < 0.0001f &&
              std::abs(imported[6] * 256 - 191.85f) < 0.0001f &&
              std::abs(imported[7] * 128 - 63.85f) < 0.0001f,
          "an image inset must be relative to its texture, independent of the display card");
    check(ImageCardPositions(6, 4) ==
              std::array<float, 12>{ -3, 2, 0, 3, 2, 0, -3, -2, 0, 3, -2, 0 },
          "vertex IDs must address the top row before the bottom row");
    check(ImageCardTexCoords(256, 128, 192, 64) ==
              std::array<float, 8>{ 0, 0, 0.75, 0, 0, 0.5, 0.75, 0.5 },
          "the source card must sample its entire visible area");
    const auto padded = ResolveImageCardMapping(256, 128, 192, 64, ImageCardInset::DirectAndOutput);
    check(padded.direct == imported &&
              padded.source == ImageCardTexCoords(256, 128, 192, 64) &&
              padded.output == ImageCardTexCoords(256, 128, 256, 128, true),
          "apply the inset only when publishing and measure it in allocation pixels");
    const auto unpadded = ResolveImageCardMapping(256, 128, 192, 64, ImageCardInset::OutputOnly);
    check(unpadded.direct == padded.source && unpadded.source == padded.source &&
              unpadded.output == padded.output,
          "nopadding suppresses the direct inset without exposing unused texels");
    const auto solid = ResolveImageCardMapping(10, 10, 10, 10, ImageCardInset::None);
    check(solid.direct == ImageCardTexCoords() && solid.source == solid.direct &&
              solid.output == solid.direct,
          "a solid layer must preserve the full procedural domain through effects");
    const auto textured_solid = ResolveImageCardMapping(256, 128, 192, 64, ImageCardInset::None);
    check(textured_solid.direct == padded.source && textured_solid.source == padded.source &&
              textured_solid.output == ImageCardTexCoords(),
          "a solid layer must still exclude allocation padding from its source");
    fs::VFS vfs;
    wpscene::WPMaterial material;
    material.textures = { "diffuse" };
    ImageHeader texture;
    texture.count = 1;
    for (const auto* name : { "genericimage2", "genericimage3", "genericimage4", "passthrough",
                              "minimal", "minimalalpha", "flat" }) {
        material.shader = name;
        auto pair = FindBuiltinImageShader(vfs, material, &texture);
        check(pair.has_value(), "no standalone image shader");
        WPShaderInfo info;
        auto codes = compile(vfs, std::string(pair->fragment), info, nullptr, pair->vertex);
        Set<uint> slots;
        check(WPShaderParser::ReflectTextureSlots(codes, slots), "cannot reflect built-in shader");
        check(material.shader == "flat" ? slots.empty() : slots.size() == 1 && slots.contains(0),
              "unexpected built-in image sampler");
    }

    auto selected = [&] { return FindBuiltinImageShader(vfs, material, &texture).has_value(); };
    material.shader = "genericimage4";
    check(!FindBuiltinImageShader(vfs, material, nullptr), "unknown texture accepted");
    material.textures.clear();
    check(FindBuiltinImageShader(vfs, material, nullptr).has_value(),
          "unbound publication pass rejected");
    material.textures = { "diffuse" };
    texture.count = 0;
    check(selected(), "missing file probe prevented diffuse sampler validation");
    texture.count = 1;
    texture.isSprite = true;
    check(!selected(), "sprite treated as an ordinary image");
    texture.isSprite = false;
    texture.isVideoTexture = true;
    check(selected(), "decoded video image rejected");
    material.shader = "genericimage3";
    check(selected(), "video with layer tint rejected");
    material.shader = "genericimage2";
    auto video = FindBuiltinImageShader(vfs, material, &texture);
    check(video && video->fragment == BuiltinShaderSource("legacy.frag"),
          "unversioned video requires independent brightness and opacity");
    material.combos["VERSION"] = 1;
    check(selected(), "first versioned image program rejected");
    material.combos["VERSION"] = 2;
    check(selected(), "versioned video layer rejected");
    material.constantshadervalues = { { "Alpha", 0.56 }, { "Brightness", 2.0 } };
    auto tinted = FindBuiltinImageShader(vfs, material, &texture);
    check(tinted && tinted->fragment == BuiltinShaderSource("tint.frag"),
          "inactive legacy controls changed the versioned program");
    material.constantshadervalues.clear();
    material.combos.clear();
    material.shader = "genericimage4";
    texture.isVideoTexture = false;
    material.blending = "alphatocoverage";
    for (const auto* name : { "genericimage2", "genericimage3", "genericimage4" }) {
        material.shader = name;
        for (const auto format : { TextureFormat::R8, TextureFormat::RG8, TextureFormat::RGBA8 }) {
            texture.format = format;
            auto pair = FindBuiltinImageShader(vfs, material, &texture);
            check(pair.has_value(), "coverage draw required a shared image shader");
            WPShaderInfo info;
            info.combos["NATIVEBLENDPREP"] = "2";
            if (material.shader != "genericimage2")
                info.combos["VIVID_IMAGE_COVERAGE"] = material.shader.back();
            compile(vfs, std::string(pair->fragment), info, nullptr, pair->vertex);
        }
    }
    material.blending = "normal";
    material.combos["MASK"] = 1;
    check(!selected(), "custom image combo ignored");
    material.combos = { { "version", 2 } };
    check(selected(), "instanced image version missing");
    material.combos["version"] = 5;
    check(!selected(), "unknown image version accepted");
    material.combos.clear();
    material.use_puppet = true;
    check(!selected(), "skinned image treated as an ordinary image");
    material.use_puppet = false;

    material.textures = { "_rt_FullFrameBuffer" };
    material.shader = "composelayer";
    material.combos["CLEARALPHA"] = 1;
    auto capture = FindBuiltinImageShader(vfs, material, nullptr, true);
    check(capture && !capture->framebuffer_slot, "layer capture needs a single input");
    WPShaderInfo capture_info;
    capture_info.combos["CLEARALPHA"] = "1";
    auto capture_codes = compile(vfs, std::string(capture->fragment), capture_info,
                                 nullptr, capture->vertex);
    Set<uint> capture_slots;
    check(WPShaderParser::ReflectTextureSlots(capture_codes, capture_slots) &&
              capture_slots.size() == 1 && capture_slots.contains(0), "invalid capture samplers");

    material.textures = { "layer" };
    material.shader = "genericimage4";
    for (int mode = 0; mode <= 33; ++mode) {
        material.combos = { { "BLENDMODE", mode } };
        auto program = FindBuiltinImageShader(vfs, material, nullptr, true);
        if (mode > 32) {
            check(!program, "unimplemented mode selected");
            continue;
        }
        check(program && program->framebuffer_slot.has_value() == (mode != 0), "invalid blend selection");
        WPShaderInfo info;
        info.combos["BLENDMODE"] = std::to_string(mode);
        auto codes = compile(vfs, std::string(program->fragment), info, nullptr, program->vertex);
        Set<uint> slots;
        check(WPShaderParser::ReflectTextureSlots(codes, slots) && slots.contains(0) &&
                  slots.contains(4) == (mode != 0) && slots.size() == (mode ? 2 : 1),
              "invalid blend samplers");
    }
    material.combos.clear();

    auto shared = std::make_unique<TestHeaders>();
    shared->headers["/shaders/genericimage4.vert"] = "shared";
    shared->headers["/shaders/genericimage4.frag"] = "shared";
    check(vfs.Mount("/assets", std::move(shared), "assets"), "cannot mount shared assets");
    check(selected(), "shared assets hid a built-in shader");

    // A project may supply one stage and rely on its shared counterpart.
    auto project = std::make_unique<TestHeaders>();
    auto& files = project->headers;
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project");
    for (const auto* stage : { "vert", "frag", "geom" }) {
        files.clear();
        files[std::string("/shaders/genericimage4.") + stage] = "project";
        check(!selected(), "built-in shader hid a project override");
    }
    for (const auto* include : { "common_vertex.h", "common_blending.h", "common_fragment.h",
                                  "common_fog.h", "base/morph_vertex_v1.h" }) {
        files.clear();
        files[std::string("/shaders/") + include] = "project";
        check(!selected(), "project include did not preserve the original program");
    }
    files.clear();
    files["/shaders/common_particles.h"] = "project";
    check(selected(), "unrelated project file disabled the image path");

    fs::VFS library(false);
    check(!FindBuiltinImageShader(library, material, &texture),
          "library mode returned an embedded image program");

    wpscene::WPMaterial custom;
    files["/materials/util/composelayer_clearalpha.json"] =
        R"({"passes":[{"shader":"testOverride"}]})";
    check(wpscene::LoadMaterialAsset(vfs, "/assets/materials/util/composelayer_clearalpha.json", custom) &&
              custom.shader == "testOverride", "utility material override hidden");
    constexpr auto publication = "/assets/materials/util/effectpassthrough_4.json";
    files["/materials/util/effectpassthrough_4.json"] =
        R"({"passes":[{"shader":"genericimage4","depthtest":"disabled"}]})";
    check(wpscene::LoadMaterialAsset(vfs, publication, custom,
              { { "textures", { "layer" } }, { "combos", { { "BLENDMODE", 2 } } } }) &&
              custom.shader == "genericimage4" && custom.combos.at("BLENDMODE") == 2 &&
              custom.textures.at(0) == "layer" && custom.depthtest == "disabled",
          "explicit utility instance lost its inputs");
    files["/materials/util/effectpassthrough_4.json"] = R"({"passes":[{}]})";
    vfs.TrackRequiredReads("/assets");
    check(!wpscene::LoadMaterialAsset(vfs, publication, custom) &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/util/effectpassthrough_4.json" &&
              custom.shader == "genericimage4" && custom.textures.at(0) == "layer",
          "broken project pass was silently replaced or left a partial result");
}

Set<uint> compile_builtin(fs::VFS& vfs, const BuiltinShaderProgram& program, Combos combos,
                          std::string_view name = "builtin", bool* compiled = nullptr) {
    std::vector<WPShaderUnit> units;
    units.push_back({ ShaderType::VERTEX, std::string(program.vertex), {}, "builtin.vert" });
    if (!program.geometry.empty()) {
        units.push_back({ ShaderType::GEOMETRY, std::string(program.geometry), {}, "builtin.geom" });
        combos["GS_ENABLED"] = "1";
    }
    units.push_back({ ShaderType::FRAGMENT, std::string(program.fragment), {}, "builtin.frag" });
    WPShaderInfo info;
    for (auto& unit : units) {
        unit.src = WPShaderParser::PreShaderSrc(vfs, unit.src, &info, {});
        if (unit.src.find("#require LightingV1") != std::string::npos) {
            LightingV1Desc desc;
            desc.point = desc.directional = 1;
            desc.shadows = combos.contains("LIGHTS_SHADOW_MAPPING");
            desc.point_shadow = desc.directional_shadow = { 1 };
            if (combos.contains("LIGHTS_COOKIE")) {
                desc.spot = 1;
                desc.spot_cookie = desc.spot_shadow = { 1 };
            }
            check(ExpandRequireLightingV1(unit.src, desc), "cannot expand model lights");
        }
    }
    for (const auto& [key, value] : combos) info.combos[key] = value;
    std::vector<ShaderCode> codes;
    const bool ok = WPShaderParser::CompileToSpv(name, units, codes, vfs, &info, {});
    if (compiled) *compiled = ok;
    if (!ok) {
        std::cerr << "Could not compile " << name;
        for (const auto& [key, value] : combos) std::cerr << ' ' << key << '=' << value;
        std::cerr << '\n';
        if (compiled) return {};
        check(false, "built-in program did not compile");
    }
    check(codes.size() == units.size(), "missing stage in compiled program");
    Set<uint> slots;
    Set<std::string> uniforms;
    if (!WPShaderParser::ReflectUniforms(codes, uniforms, &slots)) {
        std::cerr << "Cannot reflect " << name << '\n';
        if (compiled) {
            *compiled = false;
            return {};
        }
        check(false, "cannot reflect program");
    }
    vulkan::ShaderReflected descriptors;
    std::vector<vulkan::Uni_ShaderSpv> stages;
    check(vulkan::GenReflect(codes, stages, descriptors), "cannot inspect descriptor layout");
    Set<uint> bindings;
    for (const auto& [name, descriptor] : descriptors.binding_map)
        check(bindings.insert(descriptor.binding).second, "overlapping descriptor bindings");
    return slots;
}

void test_project_shader_precedence() {
    for (bool embedded : { false, true }) {
        fs::VFS vfs(embedded);
        auto shared = std::make_unique<TestHeaders>();
        auto project = std::make_unique<TestHeaders>();
        auto& files = project->headers;
        constexpr auto name = "effects/pulse";
        constexpr auto vertex = "/shaders/effects/pulse.vert";
        constexpr auto fragment = "/shaders/effects/pulse.frag";
        shared->headers[vertex] = "shared vertex";
        shared->headers[fragment] = "shared fragment";
        shared->headers["/shaders/common.h"] = "shared header";
        check(vfs.Mount("/assets", std::move(shared), "assets"), "cannot mount test library");
        check(vfs.Mount("/assets", std::move(project)), "cannot mount test project");
        check(FindBuiltinProgram(vfs, name).has_value() == embedded, "wrong shared program source");
        check(vfs.Contains("/assets/shaders/effects/pulse.vert") != embedded,
              "library shader visible while using built-in shaders");
        files[fragment] = "project fragment";
        const auto mixed = FindBuiltinProgram(vfs, name);
        check(embedded ? mixed && !mixed->vertex.empty() && mixed->fragment.empty() : !mixed,
              "partial project replacement lost a stage");
        check(fs::GetFileContent(vfs, "/assets/shaders/effects/pulse.frag") == "project fragment",
              "project fragment hidden by library");
        files[vertex] = "project vertex";
        files["/shaders/common.h"] = "project header";
        check(!FindBuiltinProgram(vfs, name), "project program replaced by an internal version");
        WPShaderInfo info;
        const auto text = WPShaderParser::PreShaderSrc(vfs, "#include \"common.h\"\n", &info, {});
        check(text.find("project header") != std::string::npos, "project header not selected");
        check(!FindBuiltinProgram(vfs, "unrelated_custom_program"), "invented a missing shader");
    }
}

void test_project_surface_headers() {
    fs::VFS vfs;
    auto project = std::make_unique<TestHeaders>();
    auto& headers = project->headers;
    // A project can supply unguarded helpers with the same public signatures
    // as the shared headers. Each helper must be declared exactly once.
    headers["/shaders/common_fragment.h"] = R"(
float projectSample(float x) { return x; }
)" + std::string(BuiltinShaderSource("common_fragment.h"));
    headers["/shaders/common_pbr_2.h"] = R"(
float Distribution_GGX(vec3 n, vec3 h, float roughness) { return dot(n, h) * roughness; }
vec3 CombineLighting(vec3 direct, vec3 ambient) { return direct + ambient; }
)";
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project surface headers");
    for (auto name : { "generic4", "genericimage4" }) {
        auto program = FindBuiltinProgram(vfs, name);
        check(program.has_value(), "missing built-in surface program");
        compile_builtin(vfs, *program, { { "LIGHTING", "0" } }, name);
    }
}

void test_shared_shader_catalog() {
    // Keep this inventory independent of the build manifest. A removed
    // program or stage must fail even without an external library installed.
    static constexpr std::string_view programs[] {
        "2078835426/pixelate", "2084198056/Simple_Audio_Bars", "HLSL/dx11fallback",
        "HLSL/dx11playlistgaussian", "HLSL/dx11playlisttransition", "billboard4", "blur_h_bloom",
        "blur_k3", "brushinvert", "brushpreview", "ccsimple", "chroma4", "clippingmaskimage4",
        "combine", "combine_hdr", "combine_hdr_editor", "combine_video_hdr", "compilerbackdrop",
        "composelayer", "depthresolve", "downsample_eighth_blur_v", "downsample_quarter",
        "downsample_quarter_bloom", "downsample_quarter_linear",
        "editor/editorparticlelayerdependency", "editor/lightclusters",
        "editor/meshviewportshading", "editorpaintbrush", "editorsprite", "effectcomposebackground",
        "effects/blend", "effects/blendgradient", "effects/blur_combine",
        "effects/blur_downsample4", "effects/blur_gaussian", "effects/blur_precise_gaussian",
        "effects/blur_radial_gaussian", "effects/caustics", "effects/chromatic_aberration",
        "effects/cloudmotion", "effects/clouds", "effects/colorkey",
        "effects/cursorripple_apply_force", "effects/cursorripple_combine",
        "effects/cursorripple_simulate_force", "effects/depthparallax", "effects/depthshimmer",
        "effects/edgedetection", "effects/empty", "effects/filmgrain", "effects/fire",
        "effects/fisheye", "effects/fluidsimulation_advection", "effects/fluidsimulation_clear",
        "effects/fluidsimulation_combine", "effects/fluidsimulation_curl",
        "effects/fluidsimulation_divergence", "effects/fluidsimulation_gradientsubtract",
        "effects/fluidsimulation_normal", "effects/fluidsimulation_pressure",
        "effects/fluidsimulation_vorticity", "effects/foliagesway", "effects/glitter_combine",
        "effects/glitter_prepare", "effects/godrays_cast", "effects/godrays_combine",
        "effects/godrays_downsample2", "effects/godrays_gaussian", "effects/iris",
        "effects/lightshafts", "effects/localcontrast_combine", "effects/localcontrast_downsample4",
        "effects/localcontrast_gaussian", "effects/motionblur_accumulation",
        "effects/motionblur_combine", "effects/nitro", "effects/opacity", "effects/perspective",
        "effects/pulse", "effects/reflection", "effects/refract", "effects/scroll", "effects/shake",
        "effects/shimmer", "effects/shine_cast", "effects/shine_combine",
        "effects/shine_downsample2", "effects/shine_gaussian", "effects/skew", "effects/spin",
        "effects/swing", "effects/tint", "effects/transform", "effects/twirl", "effects/vhs",
        "effects/waterflow", "effects/wateroverlay", "effects/waterripple", "effects/waterwaves",
        "effects/xray", "error", "fade", "flag", "flat", "flatpoint", "foliage4", "font", "fur4",
        "generic", "generic2", "generic3", "generic4", "genericimage", "genericimage2",
        "genericimage3", "genericimage4", "genericparticle", "genericropeparticle",
        "hdr_downsample", "logo_sdf", "minimal", "minimalalpha", "modeldebugvectors",
        "occlusiontest", "orthogrid", "passthrough", "passthroughblend", "passthroughlinear",
        "passthroughsrgb", "puppettexturechannels", "quickeffects/heathaze",
        "quickeffects/reactivefog", "quickeffects/waterripple", "shadowcaster",
        "shadowcasterbillboard4", "shadowcasterfoliage4", "shadowcasterfur4", "shadowcasterpuppet",
        "ssao", "volumetricsback", "volumetricscombine", "volumetricsdirectional",
        "volumetricsfront", "wireframe",
    };
    fs::VFS vfs;
    vfs.TrackRequiredReads("/assets");
    size_t failures = 0;
    const auto exercise = [&](std::string_view name, Combos options = {}, bool geometry = true) {
        auto program = FindBuiltinProgram(vfs, std::string(name));
        if (!program || program->vertex.empty() || program->fragment.empty()) {
            std::cerr << "Missing built-in shader " << name << '\n';
            ++failures;
            return;
        }
        if (!geometry) program->geometry = {};
        bool ok = false;
        compile_builtin(vfs, *program, options, name, &ok);
        if (!ok) ++failures;
    };
    constexpr auto transition = "HLSL/dx11playlisttransition";
    for (auto name : programs) exercise(name, {}, name != transition);
    for (int i = 1; i <= 23; ++i)
        exercise(transition, { { "FADEEFFECT", std::to_string(i) } }, i == 16);
    for (auto name : { "genericparticle", "genericropeparticle" }) {
        exercise(name, {}, false);
        const Combos animated { { "THICKFORMAT", "1" }, { "TRAILRENDERER", "1" },
                                { "SPRITESHEET", "1" }, { "SOFTBLENDING", "1" } };
        exercise(name, animated);
        exercise(name, animated, false);
    }
    for (auto name : { "generic4", "billboard4", "genericimage4", "genericparticle" }) {
        const Combos shadow { { "LIGHTING", "1" }, { "SHADERVERSION", "70" },
                              { "LIGHTS_SHADOW_MAPPING", "1" }, { "LIGHTS_COOKIE", "1" },
                              { "SHADOW_PCSS_ENABLED", "1" }, { "LIGHTS_SHADOW_MAPPING_QUALITY", "2" } };
        exercise(name, shadow);
    }
    for (auto name : { "generic4", "generic3", "chroma4", "shadowcaster" }) {
        for (auto normals : { "0", "1" }) {
            exercise(name, { { "MORPHING", "1" }, { "MORPHING_NORMALS", normals },
                             { "SHADERVERSION", "70" } });
        }
    }
    check(!failures, "shared shader catalog incomplete");
    check(vfs.FinishTrackingReads().empty(), "shared shader required external includes");
}

void test_classic_materials() {
    fs::VFS vfs;
    wpscene::WPMaterial material;
    ImageHeader texture;
    texture.count = 1;
    auto select = [&] { return FindBuiltinClassicShader(vfs, material, &texture); };
    auto render = [&](const Set<uint>& expected) {
        auto program = select();
        check(program.has_value(), "missing classic material");
        Combos flags;
        for (const auto& [key, value] : material.combos) flags[key] = std::to_string(value);
        check(compile_builtin(vfs, *program, flags) == expected, "wrong classic sampler set");
    };

    material.shader = "genericimage";
    material.textures = { "base" };
    material.constantshadervalues["Scroll 1 X"] = -0.1;
    render({ 0 });
    material.combos["MULTI"] = 1;
    check(!select(), "missing scroll layer ignored");
    material.textures.push_back("overlay");
    render({ 0, 1 });
    material.constantshadervalues.clear();

    material.shader = "generic";
    material.combos = { { "lightmap", 1 } };
    render({ 0, 1 });
    material.combos["normalmap"] = 1;
    check(!select(), "normal map overlapped light map");
    material.textures = { "base", "normal", "light", "_rt_Reflection" };
    material.combos["detailinalpha"] = 1;
    material.combos["reflection"] = 1;
    render({ 0, 1, 2, 3 });

    material.shader = "flag";
    material.textures = { "ink", "waves", "fiber" };
    material.combos = { { "TINT", 1 } };
    material.usershadervalues["dye"] = "color2";
    render({ 0, 1, 2 });
    material.usershadervalues["dye"] = "other";
    check(!select(), "unknown color binding lost");
    material.usershadervalues.clear();

    material.shader = "billboard4";
    material.textures = { "sprite" };
    material.combos = { { "SPRITE", 1 }, { "LIGHTING", 0 }, { "FOG", 0 } };
    render({ 0 });
    material.combos["LIGHTING"] = 1;
    check(!select(), "lit billboard used an unlit sprite");
}

void test_builtin_layouts() {
    fs::VFS vfs;
    check(SpriteProbeSpan(4.0, 3.0, 10) == 3 && SpriteProbeSpan(0.0, 3.0, 10) == 1,
          "sprite probe edge clipping changed");
    check(SpriteCoverage(480, 270, 4, 579, 1, 1, 0, 960, 540) == 0 &&
              SpriteCoverage(-100, 270, 4, 579, 1, 1, 1, 960, 540) == 0 &&
              SpriteCoverage(480, 270, 4, 579, 1, 1, 0.83, 960, 540) == 1,
          "invalid sprite coverage boundary");
    const float partial = SpriteCoverage(480, 270, 8, 579, 0.5, 0.5, 1, 960, 540);
    check(partial > 0.224f && partial < 0.225f &&
              SpriteCoverage(480.5, 270.5, 8, 579, 0.5, 0.5, 1, 960, 540) == 0,
          "sprite coverage ignored subpixel position");
    SpriteProbeFrame probe;
    probe.visiblePixels = 0;
    check(SpriteCoverage(480, 270, 4, 579, 0.7, 0.7, 0.83, 960, 540, &probe, 0.25, true) == 0 &&
              probe.next && probe.next->distant && probe.next->depth == 0.25f &&
              probe.next->left < 0.5 && probe.next->right > 0.5,
          "occluded sprite must continue probing its unscaled bounds");
    probe.visiblePixels = 19;
    const auto covered = SpriteCoverage(480, 270, 4, 579, 0.7, 0.7, 0.83, 960, 540, &probe);
    probe.visiblePixels = 18;
    check(covered > 0.441f && covered < 0.443f &&
              SpriteCoverage(480, 270, 4, 579, 0.7, 0.7, 0.83, 960, 540, &probe) == covered,
          "fractional occlusion must reduce in pairs of visible pixel samples");
    probe.visiblePixels = 9;
    const auto wide = SpriteCoverage(480, 270, 4, 579, 0.7, 0.7, 0.83, 960, 540,
                                     &probe, 0.0, false, 0.5);
    check(wide > 0.392f && wide < 0.394f && probe.next &&
              std::abs((probe.next->bottom - probe.next->top) * 540 -
                       (probe.next->right - probe.next->left) * 480) < 1e-6,
          "sprite aspect must affect probe bounds and normalize visibility once");
    wpscene::WPMaterial composite;
    composite.shader = "effectcomposebackground";
    composite.textures = { "", "_rt_FullFrameBuffer" };
    auto program = FindBuiltinImageShader(vfs, composite, nullptr);
    check(program && program->framebuffer_slot == 1 &&
              compile_builtin(vfs, *program, {}) == Set<uint> { 0, 1 },
          "invalid effect background program");
    composite.textures[1] = "noise";
    check(!FindBuiltinImageShader(vfs, composite, nullptr), "unexpected background override");

    wpscene::WPMaterial material;
    material.shader = "genericimage4";
    material.textures = { "layer" };
    ImageHeader texture;
    texture.count = 1;
    texture.isSprite = true;
    material.combos["spritesheet"] = 1;
    auto select = [&](const Combos& renderer = {}) {
        return FindBuiltinImageShader(vfs, material, &texture, false, renderer);
    };
    auto sheet = select();
    check(sheet && compile_builtin(vfs, *sheet, { { "SPRITESHEET", "1" } }) == Set<uint> { 0 },
          "animated image did not compile");

    texture.isSprite = false;
    for (const auto* name : { "genericimage2", "genericimage3", "genericimage4" }) {
        material.shader = name;
        material.textures = { "base", "normal", "surface", "_rt_MipMappedFrameBuffer" };
        material.combos.clear();
        auto unlit = select();
        check(unlit && compile_builtin(vfs, *unlit, {}) == Set<uint> { 0 },
              "unlit layer required unused surface maps");
        material.combos["REFLECTION"] = 1;
        check(!select(), "unlit layer discarded a reflection input");
    }
    material.shader = "genericimage4";
    material.textures = { "layer" };
    material.combos = { { "SKINNING", 1 }, { "BONECOUNT", 7 } };
    material.use_puppet = true;
    Combos rig { { "BONECOUNT", "7" }, { "SKINNING", "1" } };
    material.combos["VERSION"] = 2;
    rig["VERSION"] = "2";
    check(select(rig).has_value(), "duplicate source version rejected");
    rig["VERSION"] = "1";
    check(!select(rig), "conflicting source versions ignored");
    rig.erase("VERSION");
    material.combos.erase("VERSION");
    check(!select({ { "BONECOUNT", "8" } }), "mismatched rig accepted");
    check(!select({ { "MORPHING", "1" } }), "unsupported morph ignored");
    for (bool opacity : { false, true }) {
        if (opacity) {
            rig["SKINNING_ALPHA"] = "1";
            material.combos["SKINNING_ALPHA"] = 1;
        }
        auto layer = select(rig);
        check(layer && compile_builtin(vfs, *layer, rig) == Set<uint> { 0 },
              "cannot compile skinned image");
        auto clipped = rig;
        for (auto key : { "CLIPPINGTARGET", "CLIPPINGUVS" }) {
            material.combos[key] = 1;
            clipped[key] = "1";
        }
        material.textures.resize(9);
        auto target = select();
        check(target && compile_builtin(vfs, *target, clipped) == Set<uint> { 0, 8 },
              "missing mask target sampler");
        material.combos.erase("CLIPPINGUVS");
        material.combos.erase("CLIPPINGTARGET");
        material.shader = "clippingmaskimage4";
        material.textures = { "layer", "mask" };
        auto mask = select();
        check(mask && compile_builtin(vfs, *mask, rig) == Set<uint> { 0, 1 },
              "invalid mask generation samplers");
        material.shader = "genericimage4";
        material.textures.resize(1);
    }
    material.shader = "generic4";
    material.combos.erase("SKINNING_ALPHA");
    rig.erase("SKINNING_ALPHA");
    auto mesh = FindBuiltinModelShader(vfs, material, &texture, rig);
    check(mesh && compile_builtin(vfs, *mesh, rig) == Set<uint> { 0 },
          "cannot compile skinned model");
}

void test_generated_meshes() {
    fs::VFS vfs;
    auto project = std::make_unique<TestHeaders>();
    auto& files = project->headers;
    files["/materials/triangles.json"] = R"({"passes":[{"shader":"triangles"}]})";
    files["/shaders/triangles.vert"] = vertex;
    files["/shaders/triangles.frag"] = R"(
        uniform vec4 g_Color4;
        void main() { gl_FragColor = g_Color4; }
    )";
    files["/materials/tinted.json"] = R"({"passes":[{"shader":"tinted"}]})";
    files["/shaders/tinted.vert"] = vertex;
    files["/shaders/tinted.frag"] = R"(
        uniform vec4 g_Color4; // {"material":"tint","default":"0.125 0.25 0.5 0.75"}
        void main() { gl_FragColor = g_Color4; }
    )";
    check(vfs.Mount("/assets", std::move(project)), "cannot mount model material");

    ParseContext context {};
    context.vfs = &vfs;
    context.scene = std::make_shared<Scene>();
    WPShaderValueUpdater updater(context.scene.get());
    context.shader_updater = &updater;
    SceneModelDataUpdate data;
    auto& shape = data.shapes.emplace_back();
    shape.material = "materials/triangles.json";
    shape.vertex_format = ModelVertexAttributes().front().mask;
    shape.vertex_buffer = std::vector<float> {
        -3, 0, 0, -1, 0, 0, -2, 1, 0,
         1, 0, 0,  3, 0, 0,  2, 1, 0,
    };
    data.shapes.push_back(shape);
    data.shapes.back().material = "materials/tinted.json";
    std::string error;
    const auto model = SceneModelData::Create(data, error);
    check(model != nullptr, "cannot create unindexed model");
    WPModelObject object;
    object.id = 1;
    object.model_token = context.scene->modelData.Register(model);
    ParseModelObj(context, object);
    const auto& chunks = context.object_nodes.at(object.id)->GetChildren();
    check(chunks.size() == 2, "missing generated model chunk");
    const auto* mesh = chunks.front()->Mesh();
    check(mesh && mesh->IndexCount() == 0 && mesh->Primitive() == MeshPrimitive::TRIANGLE,
          "generated triangles lost their vertex order");
    const auto& defaults = mesh->Material()->customShader.shader->default_uniforms;
    const auto& color = defaults.at("g_Color4");
    check(color.size() == 4 && color[0] == 1 && color[1] == 1 && color[2] == 1 && color[3] == 1,
          "a model without an image owner must preserve texture and vertex colors");
    const auto& tinted = chunks.back()->Mesh()->Material()->customShader.shader->default_uniforms;
    const auto& tint = tinted.at("g_Color4");
    check(tint.size() == 4 && tint[0] == 0.125f && tint[1] == 0.25f && tint[2] == 0.5f &&
              tint[3] == 0.75f, "model color fallback replaced a shader default");

    SceneTextPrimitive text;
    text.layout.visible_display_size = { 40, 20 };
    SceneMesh card, draw;
    RebuildTextPrimitiveVisibleMesh(&card, text);
    draw.ChangeMeshDataFrom(card);
    check(draw.IndexCount() == 0 && draw.Primitive() == MeshPrimitive::TRIANGLE_STRIP,
          "shared text card lost its triangle strip");
}

void test_builtin_models() {
    fs::VFS vfs;
    wpscene::WPMaterial material;
    material.shader = "generic4";
    material.textures = { "albedo" };
    ImageHeader texture;
    texture.count = 1;
    const auto program = FindBuiltinModelShader(vfs, material, &texture);
    check(program.has_value(), "missing model shader");
    check(compile_builtin(vfs, *program, {}) == Set<uint> { 0 }, "unexpected model sampler");
    check(compile_builtin(vfs, *program, { { "REFLECTION", "1" } }) == Set<uint> { 0, 3 },
          "model reflection lost its mip chain");
    check(compile_builtin(vfs, *program, { { "LIGHTING", "0" } }) == Set<uint> { 0 },
          "unexpected unlit model sampler");
    check(compile_builtin(vfs, *program, { { "LIGHTING", "1" }, { "LIGHTS_COOKIE", "1" } }) ==
              Set<uint> { 0, 7 }, "projected light needs a cookie even with shadows disabled");
    for (int quality : { 1, 2, 4 }) {
        auto flags = Combos { { "LIGHTING", "1" }, { "LIGHTS_SHADOW_MAPPING", "1" },
                              { "LIGHTS_SHADOW_MAPPING_QUALITY", std::to_string(quality) } };
        check(compile_builtin(vfs, *program, flags) == Set<uint> { 0, 6 },
              "shadowed model lost its atlas");
        flags["LIGHTS_COOKIE"] = "1";
        check(compile_builtin(vfs, *program, flags) == Set<uint> { 0, 6, 7 },
              "cookie and depth atlas shared a sampler");
    }
    material.combos["REFLECTION"] = 1;
    check(FindBuiltinModelShader(vfs, material, &texture) &&
              compile_builtin(vfs, *program, { { "REFLECTION", "1" } }) == Set<uint> { 0, 3 },
          "missing model reflection input");
    auto animated = Combos { { "SKINNING", "1" }, { "BONECOUNT", "24" }, { "MORPHING", "1" },
                             { "MORPHING_NORMALS", "1" }, { "LIGHTING", "0" } };
    check(compile_builtin(vfs, *program, animated) == Set<uint> { 0, 5 },
          "animated model lost its displacement map");
    animated["LIGHTING"] = animated["NORMALMAP"] = animated["RIMLIGHTING"] = "1";
    animated["PBRMASKS"] = animated["METALLIC_MAP"] = animated["EMISSIVE_MAP"] = "1";
    check(compile_builtin(vfs, *program, animated) == Set<uint> { 0, 1, 2, 5 },
          "lit model lost its surface maps");
    material.combos["SHADINGGRADIENT"] = 1;
    check(!FindBuiltinModelShader(vfs, material, &texture), "unsupported model features ignored");
    material.shader = "genericimage4";
    material.combos = { { "LIGHTING", 1 } };
    material.textures = { "layer", "", "emission" };
    auto lit = FindBuiltinLitLayer(vfs, material, &texture);
    check(lit.has_value(), "lit image variant missing");
    material.textures[1] = "normal";
    material.combos["NORMALMAP"] = 1;
    auto mapped = FindBuiltinLitLayer(vfs, material, &texture);
    check(mapped.has_value(), "lit layer with a tangent-space normal map rejected");
    for (const auto* pre : { "0", "1" }) {
        Combos flags { { "LIGHTING", "1" }, { "PRELIGHTING", pre },
                       { "PBRMASKS", "1" }, { "EMISSIVE_MAP", "1" } };
        check(compile_builtin(vfs, *lit, flags) == Set<uint> { 0, 2 },
              "lit image lost its emission map");
        flags["NORMALMAP"] = "1";
        flags["LIGHTS_COOKIE"] = "1";
        flags["SCENE_ORTHO"] = pre;
        check(compile_builtin(vfs, *mapped, flags) == Set<uint> { 0, 1, 2, 7 },
              "lit image lost its tangent-space normal or projected light");
    }
    for (const auto* name : { "genericimage2", "genericimage3" }) {
        material.shader = name;
        const auto legacy = FindBuiltinLitLayer(vfs, material, &texture);
        check(legacy.has_value(), "legacy lit layer rejected");
        for (const auto* pre : { "0", "1" }) {
            Combos flags { { "LIGHTING", "1" }, { "PRELIGHTING", pre },
                           { "PBRMASKS", "1" }, { "EMISSIVE_MAP", "1" },
                           { "SCENE_ORTHO", "1" }, { "NORMALMAP", "1" } };
            if (material.shader == "genericimage2") {
                flags["VIVID_PACKED_LIGHTS"] = "1";
            } else {
                flags["LIGHTS_POINT"] = "2";
                flags["LIGHTS_SPOT"] = "1";
                flags["LIGHTS_TUBE"] = "1";
            }
            check(compile_builtin(vfs, *legacy, flags) == Set<uint> { 0, 1, 2 },
                  "legacy lit layer lost its normal or emission map");
        }
    }
}

void test_builtin_particles() {
    fs::VFS vfs;
    // Package-authored particle programs can request the helper API without
    // using a built-in geometry stage.
    constexpr auto particle_vertex = R"(
#include "common_particles.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Result;
void main() {
    vec3 u, v;
    ComputeParticleTangents(a_Position, u, v);
    vec3 p = ComputeParticlePosition(a_TexCoord, 1.0, vec4(a_Position, 1.0), u, v);
    float fade;
    gl_Position = ComputeParticleProjectedPosition(p, fade);
    vec2 cell;
    float blend;
    ComputeSpriteFrame(fade, v_Result, cell, blend);
    v_Result.xy += cell * blend;
}
)";
    constexpr auto fragment = R"(
varying vec4 v_Result;
void main() { gl_FragColor = v_Result; }
)";
    WPShaderInfo input;
    input.combos = { { "DEPTHOFFSET", "1" }, { "GS_ENABLED", "1" },
                     { "SPRITESHEETBLENDNPOT", "1" } };
    compile(vfs, fragment, input, nullptr, particle_vertex);
    wpscene::WPMaterial material;
    material.shader = "genericparticle";
    material.textures = { "particle" };
    material.constantshadervalues["ui_editor_properties_overbright"] = 0.5;
    ImageHeader texture;
    texture.count = 1;
    texture.width = texture.height = 512;
    texture.mapWidth = 450;
    texture.mapHeight = 400;
    Combos renderer { { "ORIENTATION", "0" }, { "SPRITESHEETBLEND", "1" } };
    auto select = [&] { return FindBuiltinParticleShader(vfs, material, &texture, renderer); };
    material.blending = "additive";
    material.usershadervalues["schemecolor"] = "tint";
    check(select().has_value(), "inactive particle tint does not change the program");
    material.usershadervalues["other"] = "ui_editor_properties_overbright";
    check(!select(), "active user-driven particle brightness still requires a compatible program");
    material.usershadervalues.clear();
    for (const bool trail : { false, true }) {
        if (trail) {
            renderer["TRAILRENDERER"] = "1";
            check(!select(), "trail requires velocity input");
            renderer["THICKFORMAT"] = "1";
        }
        for (const bool sheet : { false, true }) {
            texture.isSprite = sheet;
            material.blending = sheet ? "translucent" : "additive";
            for (const auto format : { TextureFormat::R8, TextureFormat::RG8,
                                       TextureFormat::RGBA8, TextureFormat::BC3 }) {
                texture.format = format;
                const auto program = select();
                check(program && !program->geometry.empty(), "incomplete particle stages");
                auto flags = renderer;
                if (sheet) {
                    flags["THICKFORMAT"] = flags["SPRITESHEET"] = "1";
                    flags["SPRITESHEETBLENDNPOT"] = "1";
                }
                flags["TEX0FORMAT"] = format == TextureFormat::R8 ? "FORMAT_R8" :
                                      format == TextureFormat::RG8 ? "FORMAT_RG88" :
                                      format == TextureFormat::BC3 ? "FORMAT_DXT5" : "FORMAT_RGBA8888";
                const auto slots = compile_builtin(vfs, *program, flags);
                check(slots.size() == 1 && slots.contains(0), "wrong particle texture slots");
                if (!trail && format == TextureFormat::RGBA8) {
                    flags["SCENE_ORTHO"] = "1";
                    check(compile_builtin(vfs, *program, flags) == slots,
                          "orthographic sprite changed its texture bindings");
                }
            }
        }
    }
    material.combos["CUTOUT"] = 0;
    check(select().has_value(), "explicitly disabled cutout rejected");
    material.combos["CUTOUT"] = 2;
    check(!select(), "unknown cutout mode selected");
    material.combos["CUTOUT"] = 1;
    material.constantshadervalues["ui_editor_properties_cutout_opacity"] = 0.8;
    material.combos["REFRACT"] = 1;
    check(!select(), "refraction without a normal map selected");
    material.textures.emplace_back("normal");
    ImageHeader normal;
    normal.count = 1;
    for (auto orientation : { "0", "1", "2" }) {
        renderer["ORIENTATION"] = orientation;
        auto program = FindBuiltinParticleShader(vfs, material, &texture, renderer, &normal);
        check(program && program->framebuffer_slot == 3, "missing refraction framebuffer");
        auto flags = renderer;
        flags["CUTOUT"] = flags["REFRACT"] = flags["SPRITESHEET"] = "1";
        check(compile_builtin(vfs, *program, flags) == Set<uint> { 0, 1, 3 },
              "incorrect refraction samplers");
        renderer.erase("TRAILRENDERER");
        renderer.erase("THICKFORMAT");
    }
    material.textures.resize(1);
    material.combos.clear();
    renderer["ORIENTATION"] = "3";
    check(!select(), "unsupported orientation selected");
    renderer["ORIENTATION"] = "0";
    texture.isSprite = false;
    material.shader = "genericropeparticle";
    material.textures.emplace_back();
    renderer.erase("TRAILRENDERER");
    check(!select(), "ribbon missing its subdivision count");
    for (const auto* steps : { "0", "1", "3", "16" }) {
        renderer["TRAILSUBDIVISION"] = steps;
        for (bool history : { true, false }) {
            renderer.erase(history ? "THICKFORMAT" : "TRAILRENDERER");
            renderer[history ? "TRAILRENDERER" : "THICKFORMAT"] = "1";
            const auto program = select();
            check(program && !program->geometry.empty(), "missing ribbon program");
            check(compile_builtin(vfs, *program, renderer) == Set<uint> { 0 },
                  "wrong ribbon samplers");
        }
    }
    for (const auto* invalid : { "-1", "17", "3x" }) {
        renderer["TRAILSUBDIVISION"] = invalid;
        check(!select(), "invalid ribbon subdivision count accepted");
    }
    material.shader = "genericparticle";
    renderer.erase("TRAILSUBDIVISION");
    renderer.erase("THICKFORMAT");
    check(select().has_value(), "empty trailing sampler rejected");
    auto project = std::make_unique<TestHeaders>();
    project->headers["/shaders/genericparticle.geom"] = "custom";
    check(vfs.Mount("/assets", std::move(project)), "cannot mount particle project");
    check(!select(), "project geometry stage was replaced");
}

void test_builtin_volumes() {
    fs::VFS vfs;
    wpscene::WPMaterial pass;
    auto render = [&](const Set<uint>& expected) {
        const auto program = FindBuiltinVolumeShader(vfs, pass);
        check(program.has_value(), "missing volume program");
        Combos flags;
        for (const auto& [key, value] : pass.combos) flags[key] = std::to_string(value);
        check(compile_builtin(vfs, *program, flags) == expected, "incorrect volume sampler set");
    };
    pass.shader = "volumetricsback";
    render({});
    pass.shader = "blur_k3";
    pass.textures = { std::string(SpecTex_VolumetricsLightBuffer) };
    pass.combos["VERTICAL"] = 0;
    render({ 0 });
    pass.textures[0] = SpecTex_VolumetricsLightBufferB;
    pass.combos["VERTICAL"] = 1;
    render({ 0 });
    pass = {};
    pass.shader = "volumetricscombine";
    pass.textures = { std::string(SpecTex_VolumetricsLightBuffer), std::string(SpecTex_VolumetricsBack) };
    pass.combos["DEPTHAWARE"] = 0;
    render({ 0 });
    pass.textures[1] = SpecTex_FullDepthBuffer;
    pass.combos.clear();
    render({ 0, 1 });
    pass.textures[1] = "custom";
    check(!FindBuiltinVolumeShader(vfs, pass), "custom volume depth input was replaced");

    for (int quality = 1; quality <= 4; ++quality) {
        pass = {};
        pass.shader = "volumetricsfront";
        if (quality >= 3) pass.combos["FULLSCREEN"] = 1;
        pass.combos["QUALITY"] = quality;
        pass.combos["SHADOW"] = 0;
        render({ 1, 3 });
        pass.combos["SHADOW"] = 1;
        pass.combos["COOKIE"] = 1;
        pass.textures = { "", "", "pattern" };
        render({ 0, 1, 2, 3 });
        pass.combos.erase("COOKIE");
        pass.textures.clear();
        pass.combos["POINTLIGHT"] = 1;
        render({ 0, 1, 3 });
    }
}

void test_font_asset_lookup() {
    fs::VFS vfs;
    auto library = std::make_unique<TestHeaders>();
    library->headers["/fonts/library.otc"] = "shared";
    check(vfs.Mount("/assets", std::move(library), "assets"), "cannot mount library fonts");
    auto project = std::make_unique<TestHeaders>();
    project->headers["/fonts/local.ttc"] = "project";
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project fonts");
    for (auto path : { "fonts/local.ttc", "fonts/library.otc" })
        check(IsSupportedFontAssetPath(path) && !CanDeferExternalFont(vfs, path),
              "font collection not found through the scene VFS");
    for (auto path : { "fonts/missing.TtC", "fonts/missing.OTC", "fonts/a.ttf", "fonts/b.otf" })
        check(CanDeferExternalFont(vfs, path), "missing font treated as a system family");
    check(!IsSupportedFontAssetPath("systemfont_arial") && !IsSupportedFontAssetPath("fonts/a.ttc.bak"),
          "non-font request treated as a font file");
}

void test_builtin_include_precedence() {
    fs::VFS vfs;
    auto shared = std::make_unique<TestHeaders>();
    shared->headers["/shaders/common_normal.h"] = "shared";
    check(vfs.Mount("/assets", std::move(shared), "assets"), "cannot mount headers");
    auto project = std::make_unique<TestHeaders>();
    auto& headers = project->headers;
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project headers");
    const auto expand = [&] {
        WPShaderInfo info;
        return WPShaderParser::PreShaderSrc(vfs, "#include \"common_fragment.h\"\n", &info, {});
    };
    check(expand().find("VIVID_NORMAL_INCLUDED") != std::string::npos,
          "shared header shadowed nested built-in");
    headers["/shaders/common_normal.h"] = "#define MY_FORMAT_OVERRIDE 1\n";
    check(expand().find("MY_FORMAT_OVERRIDE") != std::string::npos,
          "nested project header override missing");
    vfs.TrackRequiredReads("/assets");
    check(!vfs.Contains("/assets/optional"), "unknown optional stage present");
    check(!vfs.Require("/cache/missing"), "unknown cache entry present");
    check(vfs.FinishTrackingReads().empty(), "optional lookup recorded as required");
    vfs.TrackRequiredReads("/assets");
    check(!vfs.Require("/assets/layer.json"), "unexpected layer file");
    check(!vfs.Require("/assets/other.json"), "unexpected second file");
    check(vfs.FinishTrackingReads() == "missing file: /assets/layer.json", "missing dependency order lost");
    vfs.TrackRequiredReads("/assets");
    vfs.ReportInvalidFile("/assets/fonts/empty.ttf");
    check(!vfs.Require("/assets/later"), "unexpected later file");
    check(vfs.FinishTrackingReads() == "invalid file: /assets/fonts/empty.ttf",
          "invalid file reported as missing");
}

void test_polar_coordinates() {
    fs::VFS vfs;
    WPShaderInfo info;
    const auto codes = compile(vfs, R"(
uniform vec4 u_Ray;
void main() {
    vec4 r = u_Ray;
    vec4 angles = atan2(r, r.wzyx) + atan(r);
    angles.xyz += atan(r.xyz, r.zxy) + atan2(r.zxy, r.w);
    angles.xy += atan(r.xy, r.yx) + atan2(r.z, r.xy);
    angles.z += atan(r.x, r.y) + atan(r.z);
    angles.xy += mix(r.x, r.y, r.zw) + mix(r.xy, 1.0, r.zw);
    angles.xyz += mix(r.xyz, r.zyx, r.w) + mix(0.0, r.xyz, r.z);
    angles.xyz += mix(r, r.zyx, r.w) + mix(r.xyz, r, r.yzw);
    angles.xy += mix(r.yz, r, r.xyz) + mix(r.wzy, r.x, r.xy);
    angles += mix(r, r.wzyx, r) + mix(r, 1.0, r.w);
    gl_FragColor = angles + vec4(length(r.x), length(r.xy), length(r.xyz), length(r));
}
)", info);
    check(codes.size() == 2 && !codes.back().empty(), "polar projection overloads failed");
}

void test_stale_cache() {
    fs::VFS vfs;
    auto cache = std::make_unique<StaleCache>();
    auto& rebuilds = cache->rebuilds;
    auto& only_header = cache->only_header;
    check(vfs.Mount("/cache", std::move(cache), "cache"), "cannot mount stale cache");
    WPShaderInfo info;
    const std::string src = "uniform float g_Test; // {\"material\":\"factor\",\"default\":0.7}\n"
                            "void main() { gl_FragColor = CAST4(g_Test); }\n";
    auto codes = compile(vfs, src, info);
    check(codes.size() == 2 && !codes.front().empty(), "old binary accepted as a hit");
    check(rebuilds.size() == 4 && rebuilds[0].ends_with(".wpmeta") &&
              rebuilds[1].ends_with(".wpmeta") && rebuilds[2].ends_with(".wpsrc") &&
              rebuilds[3].ends_with(".spvs"),
          "stale metadata, prepared source or binary was not rebuilt");
    for (bool truncated : { true, false }) {
        only_header = truncated;
        rebuilds.clear();
        WPShaderInfo fresh;
        const auto result = compile(vfs, src, fresh);
        check(result == codes && fresh.alias.contains("factor") && fresh.svs.contains("g_Test"),
              "shader cache lost code or metadata");
        check(rebuilds.size() == (truncated ? 4u : 0u), "unexpected shader cache hit or rewrite");
    }
}

void test_load_programs() {
    fs::VFS vfs;
    check(vfs.Mount("/cache", std::make_unique<StaleCache>(), "cache"), "cannot mount cache");
    Scene scene;
    scene.scene_id = "programs";
    scene.shaderLoadCache = std::make_shared<WPShaderLoadCache>();
    const std::string fragment = R"(
uniform float g_Test; // {"material":"factor","default":0.7}
#if USE_FACTOR
void main() { gl_FragColor = CAST4(g_Test); }
#else
void main() { gl_FragColor = CAST4(1.0); }
#endif
)";
    auto load = [&](const std::string& source, bool use_factor, bool flip) {
        WPShaderInfo info;
        std::array<WPShaderUnit, 2> units {{
            { ShaderType::VERTEX, vertex, {}, "shared.vert" },
            { ShaderType::FRAGMENT, source, {}, "shared.frag" },
        }};
        std::vector<WPShaderTexInfo> textures {{ .enabled = true, .screenSpaceSampleYFlip = flip }};
        for (auto& unit : units) {
            unit.src = WPShaderParser::PreShaderSrc(vfs, unit.src, &info, textures,
                                                    scene.shaderLoadCache.get());
        }
        check(info.alias.contains("factor") && info.svs.contains("g_Test"),
              "shared shader metadata was lost");
        info.combos["USE_FACTOR"] = use_factor ? "1" : "0";
        return WPShaderParser::LoadProgram(scene, units, vfs, &info, textures);
    };
    const auto first = load(fragment, true, false);
    check(first && first->reflection.accessed_uniforms.contains("g_Test") &&
              first == load(fragment, true, false), "matching programs were not shared");
    const auto alternate = load(fragment, false, false);
    check(alternate && alternate != first && !alternate->reflection.accessed_uniforms.contains("g_Test"),
          "shader combinations shared an incompatible layout");
    const auto flipped = load(fragment, true, true);
    const auto edited = load(fragment + "\n", true, false);
    check(flipped && flipped != first && edited && edited != first,
          "texture options or stage sources were omitted from program identity");
    scene.shaderLoadCache.reset();
    const auto live = load(fragment, true, false);
    check(live && live != first && first->stages.size() == 2 &&
              first->stages.back()->spirv == live->stages.back()->spirv,
          "releasing load-time records invalidated the live program");
}

void test_scoped_includes() {
    fs::VFS vfs;
    constexpr auto repeated = R"(
#if 0
#include "common_vertex.h"
#endif
#include "common_vertex.h"
#include "common_vertex.h"
void main() {
    mat3 frame = BuildTangentSpace(vec3(0.0, 0.0, 1.0), vec4(1.0, 0.0, 0.0, 1.0));
    gl_FragColor = vec4(frame[0], 1.0);
}
)";
    WPShaderInfo reference;
    check(compile(vfs, repeated, reference).size() == 2, "nested vertex includes are not idempotent");
    auto headers = std::make_unique<TestHeaders>();
    headers->headers["/shaders/filter.h"] = R"(
#include "sample.h"
vec4 filterValue() {
    return readTexel(MAKE_SAMPLER2D_ARGUMENT(SOURCE));
}
)";
    headers->headers["/shaders/sample.h"] = R"(
vec4 readTexel(DECLARE_SAMPLER2D_PARAMETER(image)) {
    return texSample2D(image, vec2(0.5, 0.5));
}
)";
    check(vfs.Mount("/assets", std::move(headers)), "cannot mount test headers");

    const char* fragment = R"(
#if REQUIRE_MISSING
#include "not-present.h"
#endif
#if BLEND
    #define SOURCE g_Texture2
    uniform sampler2D g_Texture2;
    #include "filter.h"
#else
    #define filterValue() CAST4(1.0)
#endif
void main() {
    gl_FragColor = filterValue();
}
)";
    vfs.TrackRequiredReads("/assets");
    for (const bool enabled : { false, true }) {
        WPShaderInfo info;
        info.combos["BLEND"] = enabled ? "1" : "0";
        auto codes = compile(vfs, fragment, info);
        Set<uint> slots;
        check(WPShaderParser::ReflectTextureSlots(codes, slots), "cannot reflect test shaders");
        check(slots.contains(2) == enabled, "sampler survived the wrong conditional branch");
    }
    check(vfs.FirstReadError().empty(), "an inactive include became a required resource");
    WPShaderInfo missing;
    missing.combos["REQUIRE_MISSING"] = "1";
    std::array<WPShaderUnit, 2> stages {{
        { ShaderType::VERTEX, vertex, {}, "probe.vert" },
        { ShaderType::FRAGMENT, fragment, {}, "probe.frag" },
    }};
    for (auto& stage : stages)
        stage.src = WPShaderParser::PreShaderSrc(vfs, stage.src, &missing, {});
    std::vector<ShaderCode> codes;
    check(!WPShaderParser::CompileToSpv("probe", stages, codes, vfs, &missing, {}) &&
              vfs.FinishTrackingReads() == "missing file: /assets/shaders/not-present.h",
          "an active include failure must identify the missing resource");
}

void test_effect_programs(const char* library) {
    using namespace wallpaper::wpscene;
    using Json = nlohmann::json;
    fs::VFS vfs;
    const LightingV1Desc lights {};
    if (library) {
        check(vfs.Mount("/assets", std::make_unique<fs::SharedAssetsFs>(library), "assets"),
              "missing asset library");
        std::set<std::string> materials;
        std::set<std::string> programs;
        for (const auto* effect : {
                 "_empty", "blend", "blendgradient", "blur", "blurprecise", "blurradial",
                 "chromaticaberration", "cloudmotion", "clouds", "colorkey", "cursorripple",
                 "depthparallax", "depthshimmer", "edgedetection", "filmgrain", "fire", "fisheye",
                 "fluidsimulation", "foliagesway", "glitter", "godrays", "iris", "lightshafts",
                 "localcontrast", "motionblur", "nitro", "opacity", "perspective", "pulse",
                 "reflection", "refraction", "scroll", "shake", "shimmer", "shine", "skew",
                 "spin", "swing", "tint", "transform", "twirl", "vhs", "watercaustics",
                 "waterflow", "wateroverlay", "waterripple", "waterwaves", "xray" }) {
            Json graph;
            const auto path = std::string("/assets/effects/") + effect + "/effect.json";
            check(ReadAssetObject(vfs, path, graph), "effect unavailable in asset library");
            for (const auto& step : graph.at("passes")) {
                if (step.contains("command")) continue;
                const auto name = step.at("material").get<std::string>();
                Json description;
                if (step.value("compose", false)) {
                    check(ReadAssetObject(vfs, "/assets/" + name, description),
                          "missing composition input");
                    continue;
                }
                if (!materials.insert(name).second) continue;
                check(ReadAssetObject(vfs, "/assets/" + name, description),
                      "effect references an unavailable material");
                for (const auto& pass : description.at("passes")) {
                    WPMaterial material;
                    material.shader = pass.at("shader").get<std::string>();
                    programs.insert(material.shader);
                    const auto pair = FindBuiltinEffectShader(vfs, material);
                    check(pair && !pair->vertex.empty() && !pair->fragment.empty(),
                          "effect material references an external program");
                    WPShaderInfo info;
                    if (pass.contains("combos")) {
                        for (const auto& [key, value] : pass.at("combos").items())
                            info.combos[key] = value.dump();
                    }
                    const bool lit = pair->fragment.find("#require LightingV1") != std::string_view::npos;
                    compile(vfs, std::string(pair->fragment), info, lit ? &lights : nullptr, pair->vertex);
                }
            }
        }
        check(materials.size() == 76 && programs.size() == 70, "incomplete effect program coverage");
        check(vfs.Unmount("/assets"), "cannot detach library");
    }

    auto shared = std::make_unique<TestHeaders>();
    auto& stock = shared->headers;
    check(vfs.Mount("/assets", std::move(shared), "assets"), "cannot mount effect assets");
    auto project = std::make_unique<TestHeaders>();
    auto& overrides = project->headers;
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project effects");
    WPMaterial material;
    material.shader = "effects/fluidsimulation_advection";
    auto legacy = [&](const char* profile = nullptr) {
        return UseLegacyBuiltinEffect(vfs, material.shader, profile);
    };
    check(!legacy() && legacy("legacy"), "sparse effect profile selection failed");
    overrides["/shaders/effects/fluidsimulation_advection.vert"] = "project vertex";
    overrides["/shaders/effects/fluidsimulation_advection.frag"] = "project fragment";
    check(!legacy(), "project stages changed the shared effects profile");
    stock["/shaders/effects/fluidsimulation_advection.vert"] = "shared stage";
    check(!legacy(), "incomplete shared program selected a legacy profile");
    overrides.clear();
    stock["/shaders/effects/fluidsimulation_advection.frag"] = "shared fragment";
    overrides["/shaders/effects/fluidsimulation_cursor.h"] = "project cursor";
    check(legacy() && !legacy("current"), "old effect directory went undetected");
    overrides.clear();
    stock["/shaders/effects/fluidsimulation_cursor.h"] = "cursor helper";
    check(!legacy(), "new effect directory treated as legacy");
    check(FindBuiltinEffectShader(vfs, material).has_value(), "shared program replaced a built-in");
    for (const auto* suffix : { ".vert", ".geom", ".frag" }) {
        overrides.clear();
        overrides["/shaders/" + material.shader + suffix] = "project stage";
        check(!FindBuiltinEffectShader(vfs, material), "a project stage was silently replaced");
    }
    material.shader = "effects/custom";
    check(!FindBuiltinEffectShader(vfs, material), "unknown effect unexpectedly claimed");
}

void test_effect_headers() {
    fs::VFS vfs;
    constexpr auto depth_sample = R"(
uniform sampler2D g_Texture0;
#define SOFTBLEND_DEPTH_SAMPLER g_Texture0
#include "common_softblending.h"
#undef SOFTBLEND_DEPTH_SAMPLER
void main() {
    gl_FragColor = CAST4(ComputeSoftBlend(vec4(0.0, 0.0, 0.5, 1.0)));
}
)";
    WPShaderInfo soft;
    soft.combos["SOFTBLENDING"] = "1";
    check(compile(vfs, depth_sample, soft).size() == 2, "depth sampler alias was reordered");
    constexpr auto fragment = R"(
uniform sampler2D g_Texture0;
#define SOFTBLEND_DEPTH_SAMPLER g_Texture0
#if USE_RAMP
uniform sampler2D g_Texture4;
#define GRADIENT_SAMPLER g_Texture4
#endif
#define RIM_LIGHTING_EXPONENT 2.0
#define RIM_LIGHTING_AMOUNT 0.6
#include "common_pbr.h"
#include "common_softblending.h"
#include "common_fog.h"
uniform vec3 g_ViewDirection;
void main() {
    vec3 eye = normalize(g_ViewDirection);
    vec3 normal = vec3(0.0, 0.0, 1.0);
    vec3 incident = ComputePBRLight(normal, eye, eye, normal, CAST3(1.0), CAST3(0.04), 0.3, 0.8);
    vec2 fog = CalculateFogPixelState(length(g_ViewDirection), eye.y);
    vec3 color = ApplyFog(CombineLighting(incident, normal), fog);
    gl_FragColor = vec4(color, ApplyFogAlpha(ComputeSoftBlend(vec4(eye, 1.0)), fog));
}
)";
    for (int flags = 0; flags < 4; ++flags) {
        WPShaderInfo info;
        const auto distance = flags & 1 ? "1" : "0";
        const auto height = flags & 2 ? "1" : "0";
        info.combos = { { "FOG_DIST", distance }, { "FOG_HEIGHT", height },
                        { "USE_RAMP", height }, { "RIMLIGHTING", distance },
                        { "SOFTBLENDING", "1" }, { "HDR", height } };
        const auto codes = compile(vfs, fragment, info);
        Set<uint> slots;
        Set<std::string> uniforms;
        check(WPShaderParser::ReflectUniforms(codes, uniforms, &slots), "effect probe reflection");
        check(slots.contains(0) && slots.contains(4) == bool(flags & 2), "effect sampler selection");
        check(uniforms.contains("g_FogDistanceColor") == bool(flags & 1) &&
                  uniforms.contains("g_FogHeightColor") == bool(flags & 2),
              "inactive fog uniform was read");
    }
}

void test_billboard_headers() {
    constexpr auto mesh = R"(
#include "common_billboard.h"
attribute vec3 a_Position;
uniform mat4 g_ViewProjectionMatrix;
void main() {
#if SPRITE && !BILLBOARD_SHADOW_PASS
    gl_Position = mul(vec4(NormalizeBillboardDirection(a_Position), 1.0), g_AltModelMatrix);
#else
    mat3 axes;
    vec3 extent;
    vec4 pos = ApplyBillboardPosition(a_Position, 0u,
#if BILLBOARD_SHADOW_PASS
                                      g_ViewProjectionMatrix,
#endif
                                      axes, extent);
    gl_Position = mul(pos, g_ViewProjectionMatrix);
#endif
}
)";
    fs::VFS vfs;
    for (int flags = 0; flags < 8; ++flags) {
        WPShaderInfo info;
        info.combos = { { "SPRITE", flags & 1 ? "1" : "0" },
                        { "BILLBOARD_SHADOW_PASS", flags & 2 ? "1" : "0" },
                        { "SKINNING", flags & 4 ? "1" : "0" }, { "BONECOUNT", "4" } };
        const auto codes = compile(vfs, "void main() { gl_FragColor = CAST4(1.0); }",
                                   info, nullptr, mesh);
        Set<std::string> uniforms;
        check(WPShaderParser::ReflectUniforms(codes, uniforms), "billboard reflection");
        check(uniforms.contains("g_AltModelMatrix") &&
                  uniforms.contains("g_RenderVar1") == ((flags & 3) != 1) &&
                  uniforms.contains("g_ViewRight") == ((flags & 3) == 0),
              "billboard inputs do not match the pass");
    }
}

void test_surface_headers() {
    fs::VFS vfs;
    constexpr auto surface = R"(
#include "common_fragment.h"
#include "common_scene_ssao.h"
#include "common_foliage.h"
uniform vec3 g_EyePosition;
void main() {
    vec3 eye = g_EyePosition;
    vec3 rgb = CalcFoliageAnimation(eye, eye, eye.xy, 0.3, eye.z, 1.0, 0.25, 0.1, 0.4,
                                   0.5, 1.0, 0.2, 3.0, 2.0, vec2(0.3, 1.1));
#if SCENESSAO && LIGHTING
    rgb -= SceneAmbientLightLoss(eye, rgb, CAST3(0.5), 0.4);
#endif
    gl_FragColor = vec4(rgb, 1.0);
}
)";
    for (int mode = 0; mode <= 4; ++mode) {
        WPShaderInfo info;
        info.combos = { { "LEAVESUVMODE", std::to_string(mode) },
                        { "SCENESSAO", mode == 0 ? "0" : "1" },
                        { "LIGHTING", mode == 1 ? "0" : "1" },
                        { "HDR", mode & 1 ? "1" : "0" } };
        Set<std::string> uniforms;
        check(WPShaderParser::ReflectUniforms(compile(vfs, surface, info), uniforms),
              "surface probe reflection");
        check(uniforms.contains("g_TextureSSAOTexel") == (mode >= 2),
              "ambient occlusion was enabled in the wrong variant");
    }
}

void test_lighting_headers() {
    SceneLight tube(Eigen::Vector3f::Ones(), 1000.0f, 1.0f);
    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    transform.col(3) << 960.0, 540.0, 350.0, 1.0;
    transform.col(0) << 0.0, 0.0, -180.0, 0.0;
    tube.SetResolvedWorldTransform(transform);
    check(tube.WorldOrigin().isApprox(Eigen::Vector3f(960, 540, 350)) &&
          tube.WorldTubeEnd().isApprox(Eigen::Vector3f(960, 540, -10)),
          "tube light lost its scaled world-space segment");

    // Minimal fixtures exercise only the call signatures. Keep the project-local legacy
    // header in front of a modern shared header to also cover mount priority.
    constexpr auto shared = R"(
vec3 CalculateProjectedCoords(vec3 p, mat4 basis) { return p; }
vec4 CalculateProjectedCoordsCascades(vec3 p, mat4 basis) { return vec4(p, 0.0); }
vec3 ComputePBRLightShadow(vec3 n, vec3 d, vec3 eye, vec3 c, vec3 lamp, float radius,
    float falloff, vec3 tint, vec3 ambient, float rough, float metal, float shadow) {
    return lamp * shadow;
}
vec3 ComputePBRLightShadowInfinite(vec3 n, vec3 d, vec3 eye, vec3 c, vec3 lamp,
    vec3 tint, vec3 ambient, float rough, float metal, float shadow) {
    return lamp * shadow;
}
)";
    constexpr auto modern = R"(
vec4 CalculateProjectedCoordsPoint(vec3 p, vec3 origin, vec2 scale, vec4 coeff, vec4 region) {
    return vec4(p.xy * scale, p.z, 1.0);
}
#if LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
float PerformFixedShadowMapping(vec3 p) { return saturate(p.x); }
#endif
)";
    constexpr auto legacy = R"(
vec4 CalculateProjectedCoordsPoint(vec3 p, vec3 origin, vec4 coeff, vec4 region) {
    return vec4(p, 1.0);
}
float PerformPointShadowMapping(vec4 p) { return p.x; }
float PerformShadowMapping(vec3 p, vec4 region) { return p.y; }
)";
    constexpr auto fragment = R"(
#include "light.h"
#require LightingV1
void main() {
    vec3 v = CAST3(0.25);
    gl_FragColor = vec4(PerformLighting_V1(v, v, v, v, v, v, 0.5, 0.0), 1.0);
}
)";
    LightingV1Desc lights;
    lights.shadows = true;
    lights.point = lights.spot = lights.directional = 1;
    lights.point_shadow = lights.spot_shadow = lights.directional_shadow = { 1 };
    lights.point_projection_scale = ShadowPointProjectionScale(ShadowPointFovDegrees(2));

    fs::VFS vfs;
    constexpr auto material = R"(
uniform vec4 g_LPoint_Origin[1];
uniform vec4 g_LPoint_Color[1];
uniform vec4 g_LSpot_Origin[1];
uniform vec4 g_LSpot_Direction[1];
uniform vec4 g_LSpot_Color[1];
uniform vec4 g_LTube_OriginA[1];
uniform vec4 g_LTube_OriginB[1];
uniform vec4 g_LTube_Color[1];
uniform vec4 g_LDirectional_Color[1];
uniform vec4 g_LDirectional_Direction[1];
#include "common_pbr.h"
#include "common_pbr_legacy.h"
void main() {
    vec3 n = vec3(0.0, 0.0, 1.0);
    vec3 color = PerformLighting_Deprecated(n, n, n, n, n, CAST3(0.1), 0.8, 0.0);
    gl_FragColor = vec4(color, 1.0);
}
)";
    for (const bool clustered : { false, true }) {
        WPShaderInfo info;
        info.combos = { { "SHADERVERSION", clustered ? "70" : "60" },
                        { "LIGHTING", "1" }, { "LIGHTS_POINT", "1" },
                        { "LIGHTS_SPOT", "1" }, { "LIGHTS_TUBE", "1" },
                        { "LIGHTS_DIRECTIONAL", "1" } };
        const auto codes = compile(vfs, material, info);
        Set<std::string> uniforms;
        check(WPShaderParser::ReflectUniforms(codes, uniforms), "legacy lighting reflection");
        check(uniforms.contains("g_LCluster_Counts") == clustered &&
                  uniforms.contains("g_LSpot_Origin") != clustered &&
                  uniforms.contains("g_LDirectional_Color"),
              "wrong legacy light layout");
    }
    constexpr auto effect = R"(
#if LIGHTS_SHADOW_MAPPING
#define SHADOW_ATLAS_SAMPLER g_Texture6
#define SHADOW_ATLAS_TEXEL g_Texture6Texel
uniform sampler2DComparison g_Texture6;
uniform vec4 g_Texture6Texel;
#endif
#include "common_pbr_2.h"
#if LIGHTING
#require LightingV1
#endif
uniform vec3 g_AmbientColor;
void main() {
    vec3 value = g_AmbientColor;
#if LIGHTING
    vec3 incident = PerformLighting_V1(value, value, value, value, value, value, 0.5, 0.0);
    value = CombineLighting(incident, value) + CombineLighting(incident, CAST3(0.2), value);
#endif
    gl_FragColor = vec4(value, 1.0);
}
)";
    for (int quality : { 0, 1, 2, 3 }) {
        const auto enabled = quality ? "1" : "0";
        WPShaderInfo info;
        info.combos = { { "LIGHTING", enabled }, { "LIGHTS_SHADOW_MAPPING", enabled },
                        { "LIGHTS_SHADOW_MAPPING_QUALITY", std::to_string(quality) },
                        { "HDR", std::to_string(quality % 2) } };
        auto codes = compile(vfs, effect, info, &lights);
        Set<uint> slots;
        check(WPShaderParser::ReflectTextureSlots(codes, slots), "cannot reflect effect lighting");
        check(slots.contains(6) == (quality > 0), "effect shadow sampler mismatch");
    }
    check(!BuiltinShaderHeader(vfs, "common_pbr_2.h", "/assets/shaders/common_pbr_2.h").empty(),
          "missing shadow filter header");
    for (const auto* variant : { modern, legacy }) {
        auto headers = std::make_unique<TestHeaders>();
        headers->headers["/shaders/light.h"] = std::string(shared) + variant;
        check(vfs.Mount("/assets", std::move(headers)), "cannot mount lighting header");
        for (const bool enabled : { false, true }) {
            WPShaderInfo info;
            info.combos["LIGHTING"] = enabled ? "1" : "0";
            info.combos["LIGHTS_SHADOW_MAPPING_QUALITY"] = "2";
            auto codes = compile(vfs, fragment, info, &lights);
            check(codes.size() == 2, "lighting pair incomplete");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    test_project_shader_precedence();
    test_project_surface_headers();
    test_shared_shader_catalog();
    test_canvas_projection();
    test_builtin_images();
    test_classic_materials();
    test_builtin_layouts();
    test_generated_meshes();
    test_builtin_models();
    test_builtin_particles();
    test_builtin_volumes();
    test_font_asset_lookup();
    test_builtin_include_precedence();
    test_scoped_includes();
    test_effect_programs(argc == 2 ? argv[1] : nullptr);
    test_effect_headers();
    test_surface_headers();
    test_billboard_headers();
    test_lighting_headers();
    test_polar_coordinates();
    test_stale_cache();
    test_load_programs();
}
