#include "WPShaderParser.hpp"
#include "Fs/MemBinaryStream.h"
#include "Fs/VFS.h"
#include "Scene/LightingV1.hpp"
#include "Scene/ShadowAtlas.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <map>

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
    std::vector<std::string> rebuilds;
    bool Contains(std::string_view) const override { return true; }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        std::string tag = path.ends_with(".wpsrc") ? "WSRC" :
                          path.ends_with(".spvs") ? "SPVS" : "WSHM";
        tag += "0000";
        tag.push_back('\0');
        return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(tag.begin(), tag.end()));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view path) override {
        rebuilds.emplace_back(path);
        return {};
    }
};

const char* vertex = R"(
attribute vec3 a_Position;
void main() {
    gl_Position = vec4(a_Position, 1.0);
}
)";

std::vector<ShaderCode> compile(fs::VFS& vfs, std::string fragment, WPShaderInfo& info,
                                const LightingV1Desc* lights = nullptr) {
    std::array<WPShaderUnit, 2> units {{
        { ShaderType::VERTEX, vertex, {}, "probe.vert" },
        { ShaderType::FRAGMENT, std::move(fragment), {}, "probe.frag" },
    }};
    for (auto& unit : units) unit.src = WPShaderParser::PreShaderSrc(vfs, unit.src, &info, {});
    if (lights) check(ExpandRequireLightingV1(units.back().src, *lights), "missing lighting stage");

    std::vector<ShaderCode> codes;
    check(WPShaderParser::CompileToSpv("probe", units, codes, vfs, &info, {}),
          "shader pair did not compile");
    return codes;
}

void test_stale_cache() {
    fs::VFS vfs;
    auto cache = std::make_unique<StaleCache>();
    auto& rebuilds = cache->rebuilds;
    check(vfs.Mount("/cache", std::move(cache), "cache"), "cannot mount stale cache");
    WPShaderInfo info;
    auto codes = compile(vfs, "void main() { gl_FragColor = CAST4(1.0); }\n", info);
    check(codes.size() == 2 && !codes.front().empty(), "old binary accepted as a hit");
    check(rebuilds.size() == 4 && rebuilds[0].ends_with(".wpmeta") &&
              rebuilds[1].ends_with(".wpmeta") && rebuilds[2].ends_with(".wpsrc") &&
              rebuilds[3].ends_with(".spvs"),
          "stale metadata, prepared source or binary was not rebuilt");
}

void test_scoped_includes() {
    fs::VFS vfs;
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
#if 0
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
    for (const bool enabled : { false, true }) {
        WPShaderInfo info;
        info.combos["BLEND"] = enabled ? "1" : "0";
        auto codes = compile(vfs, fragment, info);
        Set<uint> slots;
        check(WPShaderParser::ReflectTextureSlots(codes, slots), "cannot reflect test shaders");
        check(slots.contains(2) == enabled, "sampler survived the wrong conditional branch");
    }
}

void test_lighting_headers() {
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

int main() {
    test_scoped_includes();
    test_lighting_headers();
    test_stale_cache();
}
