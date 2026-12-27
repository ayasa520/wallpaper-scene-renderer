#pragma once

#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace wallpaper
{

// #require LightingV1 expands to PerformLighting_V1 plus the per-light uniform arrays. Snippets
// match the host injector: point/spot/tube use ComputePBRLightShadow; directional uses
// ComputePBRLightShadowInfinite; shadowed point lights go through CalculateProjectedCoordsPoint +
// PerformPointShadowMapping; shadowed spots use CalculateProjectedCoords + PerformShadowMapping;
// shadowed directionals mix three cascade projections.
struct LightingV1Desc {
    int  point { 0 };
    int  spot { 0 };
    int  directional { 0 };
    int  tube { 0 };
    bool shadows { false };
    float point_projection_scale { 1.0f };
    std::vector<char> point_shadow;
    std::vector<char> spot_shadow;
    std::vector<char> spot_cookie;
    std::vector<char> directional_shadow;
};

inline int ShadowPcfTaps(int quality) {
    if (quality <= 0) return 0;
    return quality == 1 ? 1 : 9;
}

inline std::string ExpandLightingV1(const LightingV1Desc& desc, bool fixed_filter = false) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    auto emit_vec4 = [&](std::string_view name, int count) {
        if (count <= 0) return;
        out << "uniform vec4 " << name << "[" << count << "];\n";
    };
    auto emit_mat4 = [&](std::string_view name, int count) {
        if (count <= 0) return;
        out << "uniform mat4 " << name << "[" << count << "];\n";
    };

    emit_vec4("g_LPoint_Origin", desc.point);
    emit_vec4("g_LPoint_Color", desc.point);
    emit_vec4("g_LSpot_Origin", desc.spot);
    emit_vec4("g_LSpot_Color", desc.spot);
    emit_vec4("g_LSpot_Direction", desc.spot);
    emit_vec4("g_LSpot_Exponent", desc.spot);
    emit_vec4("g_LDirectional_Color", desc.directional);
    emit_vec4("g_LDirectional_Direction", desc.directional);
    emit_vec4("g_LTube_OriginA", desc.tube);
    emit_vec4("g_LTube_OriginB", desc.tube);
    emit_vec4("g_LTube_Color", desc.tube);

    int point_shadow_n = 0;
    for (char flag : desc.point_shadow) {
        if (flag) point_shadow_n++;
    }
    int spot_shadow_n = 0;
    for (char flag : desc.spot_shadow) {
        if (flag) spot_shadow_n++;
    }
    int cookie_only_n = 0;
    for (int i = 0; i < desc.spot; ++i) {
        const bool shadow = desc.shadows && i < static_cast<int>(desc.spot_shadow.size()) &&
                            desc.spot_shadow[static_cast<size_t>(i)];
        const bool cookie = i < static_cast<int>(desc.spot_cookie.size()) &&
                            desc.spot_cookie[static_cast<size_t>(i)];
        if (cookie && ! shadow) cookie_only_n++;
    }
    int dir_shadow_n = 0;
    for (char flag : desc.directional_shadow) {
        if (flag) dir_shadow_n++;
    }
    const int cascade_n = dir_shadow_n * 3;
    const int proj_n    = cookie_only_n + (desc.shadows ? spot_shadow_n + cascade_n : 0);

    if (desc.shadows && point_shadow_n > 0) {
        emit_vec4("g_LFeature_ShadowPointProjection", desc.point);
        emit_vec4("g_LFeature_ShadowPointProjectionTransform", desc.point);
    }
    if (proj_n > 0) {
        emit_mat4("g_LFeature_ShadowProjection", proj_n);
        if (desc.shadows) emit_vec4("g_LFeature_ShadowProjectionTransform", proj_n);
    }

    // The point projector returns an atlas address. The other projectors
    // return tile-local coordinates, so apply the transform exactly once.
    // Derivatives for contact shadows are taken before tile scaling.
    if (fixed_filter && desc.shadows && (point_shadow_n || proj_n)) {
        out << R"(
float vividSampleShadow(vec3 position, vec4 region) {
#if LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
    position.xy = position.xy * region.zw + region.xy;
    return PerformFixedShadowMapping(position);
#else
    return 1.0;
#endif
}
)";
    }
    const char* sample = fixed_filter ? "vividSampleShadow" : "PerformShadowMapping";

    out << "vec3 PerformLighting_V1(vec3 worldPos, vec3 receiver, float bias, "
           "vec3 color, vec3 normal, vec3 viewVector, "
           "vec3 specularTint, vec3 ambient, float roughness, float metallic)\n{\n";
    out << "\tvec3 light = CAST3(0.0);\n";

    for (int i = 0; i < desc.point; ++i) {
        const bool shadow = desc.shadows && i < static_cast<int>(desc.point_shadow.size()) &&
                            desc.point_shadow[static_cast<size_t>(i)];
        out << "\t{\n";
        out << "\tconst uint i = " << i << ";\n";
        out << "\tvec3 lightDelta = g_LPoint_Origin[i].xyz - worldPos;\n";
        if (shadow) {
            out << "\tvec3 probe = receiver;\n"
                   "#if PUPPET_VIRTUAL_DEPTH\n"
                   "\tprobe += normalize(lightDelta) * bias;\n"
                   "#endif\n";
            out << "\tvec4 projectedCoords = CalculateProjectedCoordsPoint(probe, "
                   "g_LPoint_Origin[i].xyz, ";
            if (fixed_filter) out << "CAST2(" << desc.point_projection_scale << "), ";
            out << "g_LFeature_ShadowPointProjection[i], "
                   "g_LFeature_ShadowPointProjectionTransform[i]);\n";
            if (fixed_filter) {
                out << R"(
#if SHADOW_PCSS_ACTIVE && LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
    float shadowFactor = PerformPointShadowMapping(projectedCoords,
        g_LFeature_ShadowPointProjectionTransform[i], g_LFeature_ShadowPointProjection[i],
        1.0, gl_FragCoord.xy, ddx(projectedCoords.xyz), ddy(projectedCoords.xyz));
#else
    float shadowFactor = vividSampleShadow(projectedCoords.xyz, vec4(0.0, 0.0, 1.0, 1.0));
#endif
)";
            } else {
                out << "\tfloat shadowFactor = PerformPointShadowMapping(projectedCoords);\n";
            }
            out << "\tlight += ComputePBRLightShadow(normal, lightDelta, viewVector, color, "
                   "g_LPoint_Color[i].rgb, g_LPoint_Color[i].w, g_LPoint_Origin[i].w, "
                   "specularTint, ambient, roughness, metallic, shadowFactor);\n";
        } else {
            out << "\tlight += ComputePBRLightShadow(normal, lightDelta, viewVector, color, "
                   "g_LPoint_Color[i].rgb, g_LPoint_Color[i].w, g_LPoint_Origin[i].w, "
                   "specularTint, ambient, roughness, metallic, 1.0);\n";
        }
        out << "\t}\n";
    }

    int spot_proj = 0;
    for (int i = 0; i < desc.spot; ++i) {
        const bool shadow = desc.shadows && i < static_cast<int>(desc.spot_shadow.size()) &&
                            desc.spot_shadow[static_cast<size_t>(i)];
        const bool cookie = i < static_cast<int>(desc.spot_cookie.size()) &&
                            desc.spot_cookie[static_cast<size_t>(i)];
        out << "\t{\n";
        out << "\tconst uint i = " << i << ";\n";
        out << "\tvec3 lightDelta = g_LSpot_Origin[i].xyz - worldPos;\n";
        if (shadow || cookie) {
            out << "\tvec3 probe = receiver;\n"
                   "#if PUPPET_VIRTUAL_DEPTH\n"
                   "\tprobe += normalize(lightDelta) * bias;\n"
                   "#endif\n";
            out << "\tvec3 projectedCoords = CalculateProjectedCoords(probe, "
                   "g_LFeature_ShadowProjection[" << spot_proj << "]);\n";
            if (shadow) {
                out << "\tvec4 tile = g_LFeature_ShadowProjectionTransform[" << spot_proj << "];\n";
                if (fixed_filter) out << R"(
#if SHADOW_PCSS_ACTIVE && LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
    float nearZ = max(g_LSpot_Color[i].w * 0.001, 0.01);
    float farZ = max(g_LSpot_Color[i].w, nearZ + 0.01);
    vec2 coefficients = vec2(-nearZ, nearZ * farZ) / (farZ - nearZ);
    float shadowFactor = PerformShadowMapping(projectedCoords, tile,
        vec4(coefficients, 1.0, 0.0), 1.0, gl_FragCoord.xy, ddx(projectedCoords), ddy(projectedCoords));
#else
)";
                out << "\tfloat shadowFactor = " << sample << "(projectedCoords, tile);\n";
                if (fixed_filter) out << "#endif\n";
            }
            ++spot_proj;
        }
        if (cookie) {
            // The projector basis already includes the texture orientation.
            // Clip the light at its edges even with a repeating sampler.
            out << R"(
    vec2 uv = projectedCoords.xy;
#if SHADERVERSION >= 70
    vec3 projected = texSample2D(g_TextureLightCookie, uv).rgb;
#else
    vec3 projected = texSample2D(COOKIE_SAMPLER, uv).rgb;
#endif
    bool inside = uv.x >= 0.0 && uv.y >= 0.0 && uv.x <= 1.0 && uv.y <= 1.0;
    vec3 spotCookie = inside ? projected : vec3(0.0, 0.0, 0.0);
)";
        } else {
            // Round the scale and bias independently. Reassociating the
            // subtraction ahead of the scale shifts the edge of narrow cones.
            out << R"(
    float facing = -dot(normalize(lightDelta), g_LSpot_Direction[i].xyz);
    float outer = g_LSpot_Direction[i].w;
    float width = g_LSpot_Origin[i].w - outer;
    float factor = 1.0 / width;
    precise float t = saturate(facing * factor - outer * factor);
    float spotCookie = t * t * (3.0 - 2.0 * t);
)";
        }
        out << "\tlight += ComputePBRLightShadow(normal, lightDelta, viewVector, color, "
               "g_LSpot_Color[i].rgb * spotCookie, g_LSpot_Color[i].w, "
               "g_LSpot_Exponent[i].x, specularTint, ambient, roughness, metallic, "
            << (shadow ? "shadowFactor" : "1.0") << ");\n";
        out << "\t}\n";
    }

    int cascade_base = spot_proj;
    for (int i = 0; i < desc.directional; ++i) {
        const bool shadow = desc.shadows && i < static_cast<int>(desc.directional_shadow.size()) &&
                            desc.directional_shadow[static_cast<size_t>(i)];
        out << "\t{\n";
        out << "\tconst uint i = " << i << ";\n";
        if (shadow) {
            const int p1 = cascade_base;
            const int p2 = cascade_base + 1;
            const int p3 = cascade_base + 2;
            cascade_base += 3;
            out << "\tconst uint p1 = " << p1 << ";\n";
            out << "\tconst uint p2 = " << p2 << ";\n";
            out << "\tconst uint p3 = " << p3 << ";\n";
            out << "\tvec3 probe = receiver + g_LDirectional_Direction[i].xyz * bias;\n";
            out << "\tvec4 projectedCoords1 = CalculateProjectedCoordsCascades(probe, "
                   "g_LFeature_ShadowProjection[p1]);\n";
            out << "\tvec4 projectedCoords2 = CalculateProjectedCoordsCascades(probe, "
                   "g_LFeature_ShadowProjection[p2]);\n";
            out << "\tvec4 projectedCoords3 = CalculateProjectedCoordsCascades(probe, "
                   "g_LFeature_ShadowProjection[p3]);\n";
            out << "\tvec4 uvTransforms = mix(g_LFeature_ShadowProjectionTransform[p1], "
                   "g_LFeature_ShadowProjectionTransform[p2], projectedCoords1.w);\n";
            out << "\tuvTransforms = mix(uvTransforms, g_LFeature_ShadowProjectionTransform[p3], "
                   "projectedCoords2.w);\n";
            out << "\tprojectedCoords1.xyz = mix(projectedCoords1.xyz, projectedCoords2.xyz, "
                   "projectedCoords1.w);\n";
            out << "\tprojectedCoords1.xyz = mix(projectedCoords1.xyz, projectedCoords3.xyz, "
                   "projectedCoords2.w);\n";
            if (fixed_filter) out << R"(
#if SHADOW_PCSS_ACTIVE && LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
    vec3 selected = projectedCoords1.xyz;
    float visibility = PerformDirectionalShadowMapping(selected, uvTransforms,
        vec4(1.0, 1.0, 0.0, 0.0), gl_FragCoord.xy, ddx(selected), ddy(selected));
    float shadowFactor = max(visibility, CalculateLastShadowCascadeFade(projectedCoords3.xy));
#else
)";
            out << "\tfloat shadowFactor = max(projectedCoords3.w, " << sample
                << "(projectedCoords1.xyz, uvTransforms));\n";
            if (fixed_filter) out << "#endif\n";
            out << "\tlight += ComputePBRLightShadowInfinite(normal, "
                   "g_LDirectional_Direction[i].xyz, viewVector, color, "
                   "g_LDirectional_Color[i].rgb, specularTint, ambient, roughness, metallic, "
                   "shadowFactor);\n";
        } else {
            out << "\tlight += ComputePBRLightShadowInfinite(normal, "
                   "g_LDirectional_Direction[i].xyz, viewVector, color, "
                   "g_LDirectional_Color[i].rgb, specularTint, ambient, roughness, metallic, "
                   "1.0);\n";
        }
        out << "\t}\n";
    }

    for (int i = 0; i < desc.tube; ++i) {
        out << "\t{\n";
        out << "\tconst uint i = " << i << ";\n";
        out << "\tvec3 lightDelta = PointSegmentDelta(worldPos, g_LTube_OriginA[i].xyz, "
               "g_LTube_OriginB[i].xyz);\n";
        out << "\tlight += ComputePBRLightShadow(normal, lightDelta, viewVector, color, "
               "g_LTube_Color[i].rgb, g_LTube_Color[i].w, g_LTube_OriginA[i].w, "
               "specularTint, ambient, roughness, metallic, 1.0);\n";
        out << "\t}\n";
    }

    out << "\treturn light;\n}\n";
    out << R"(
vec3 PerformLighting_V1(vec3 p, vec3 color, vec3 normal, vec3 eye, vec3 tint,
                       vec3 base, float roughness, float metallic) {
    return PerformLighting_V1(p, p, 0.0, color, normal, eye, tint, base, roughness, metallic);
}
)";
    return out.str();
}

inline bool ExpandRequireLightingV1(std::string& src, const LightingV1Desc& desc) {
    const auto pos = src.find("#require LightingV1");
    if (pos == std::string::npos) return false;
    auto line_end = src.find('\n', pos);
    if (line_end == std::string::npos) line_end = src.size();
    // Select the interface from the resolved header, not the installed app version.
    // Older projects may supply their own PBR include alongside newer system shaders.
    const bool fixed_filter = src.find("PerformFixedShadowMapping(") != std::string::npos;
    src.replace(pos, line_end - pos, ExpandLightingV1(desc, fixed_filter));
    return true;
}

} // namespace wallpaper
