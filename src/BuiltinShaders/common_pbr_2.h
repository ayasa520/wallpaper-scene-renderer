#ifndef VIVID_EFFECT_LIGHTING
#define VIVID_EFFECT_LIGHTING

#if SHADOW_PCSS_ENABLED && !defined(GRADIENT_SAMPLER)
#define SHADOW_PCSS_ACTIVE 1
#else
#define SHADOW_PCSS_ACTIVE 0
#endif

// Numbered samplers belong to the material. Newer projects can instead
// refer to scene-level light textures by name.
#if LIGHTING
#if SHADERVERSION >= 70
uniform sampler2D g_TextureLightCookie;
#if LIGHTS_SHADOW_MAPPING_QUALITY
uniform sampler2DComparison g_TextureShadowAtlas;
uniform vec4 g_TextureShadowAtlasTexel;
#endif
#else
#define g_TextureLightCookie COOKIE_SAMPLER
#define g_TextureShadowAtlas SHADOW_ATLAS_SAMPLER
#define g_TextureShadowAtlasTexel SHADOW_ATLAS_TEXEL
#endif
#endif
#define VIVID_SHADOW_MAP g_TextureShadowAtlas
#define VIVID_SHADOW_TEXEL g_TextureShadowAtlasTexel
#include "vivid_lighting.h"
#undef VIVID_SHADOW_MAP
#undef VIVID_SHADOW_TEXEL

#if LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
// Spot and directional projections address a tile in local coordinates.
// Point projections already include the face offset and atlas transform.
float PerformShadowMapping(vec3 position, vec4 tile) {
    vec2 atlas = tile.xy + position.xy * tile.zw;
    return PerformFixedShadowMapping(vec3(atlas, position.z));
}

float PerformPointShadowMapping(vec4 face) {
    return PerformFixedShadowMapping(face.xyz);
}

#if SHADOW_PCSS_ACTIVE
#include "shadows/contact.h"
#endif

float PerformShadowMapping(vec3 position, vec4 tile, vec4 projection, float radius,
                           vec2 pixel, vec3 dx, vec3 dy) {
#if SHADOW_PCSS_ACTIVE
    vec3 p = vec3(position.xy * tile.zw + tile.xy, position.z);
    return SHADOW_PCSS_STAGE(PerformPerspectivePcss)(p, GetShadowAtlasBounds(tile),
        projection, radius, pixel, vividTileSlope(tile, dx, dy));
#else
    return PerformShadowMapping(position, tile);
#endif
}

float PerformDirectionalShadowMapping(vec3 position, vec4 tile, vec4 light,
                                      vec2 pixel, vec3 dx, vec3 dy) {
#if SHADOW_PCSS_ACTIVE
    vec3 p = vec3(position.xy * tile.zw + tile.xy, position.z);
    return SHADOW_PCSS_STAGE(PerformDirectionalPcss)(p, GetShadowAtlasBounds(tile),
        light, pixel, vividTileSlope(tile, dx, dy));
#else
    return PerformShadowMapping(position, tile);
#endif
}

float PerformPointShadowMapping(vec4 face, vec4 tile, vec4 projection, float radius,
                                vec2 pixel, vec3 dx, vec3 dy) {
#if SHADOW_PCSS_ACTIVE
    vec4 bounds = GetPointShadowAtlasBounds(face.xy, tile);
    vec2 slope = CalculateShadowReceiverDepthGradient(dx, dy);
    return SHADOW_PCSS_STAGE(PerformPerspectivePcss)(face.xyz, bounds, projection, radius, pixel, slope);
#else
    return PerformPointShadowMapping(face);
#endif
}
#endif

vec3 CombineLighting(vec3 incident, vec3 indirect) {
    return vividLitColor(indirect, incident);
}

vec3 CombineLighting(vec3 incident, vec3 floorColor, vec3 indirect) {
    return max(floorColor, vividLightingBase(indirect, incident)) + vividHighlight(incident);
}
#endif
