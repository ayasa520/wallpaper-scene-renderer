#ifndef VIVID_SURFACE_MAPS_INCLUDED
#define VIVID_SURFACE_MAPS_INCLUDED

uniform sampler2D g_Texture2; // {"components":[{"combo":"METALLIC_MAP"},{"combo":"ROUGHNESS_MAP"},{"combo":"REFLECTION_MAP"},{"combo":"EMISSIVE_MAP"}],"combo":"PBRMASKS"}
uniform vec3 g_EmissiveColor; // {"default":"1 1 1","material":"emissivecolor","type":"color"}
uniform float g_EmissiveBrightness; // {"default":1,"material":"emissivebrightness"}

vec3 vividLayerNormal(vec2 encoded) {
    // Layers store the two signed tangent coordinates in red and green,
    // independent of the channel swizzle used by mesh normal maps.
    vec2 xy = encoded * 2.0 - 1.0;
    float depth2 = (1.0 - xy.x * xy.x) - xy.y * xy.y;
    return normalize(vec3(xy, sqrt(saturate(depth2))));
}

// Channels not authored in the texture use the scalar material controls.
// Both layer and mesh programs consume the same four surface parameters.
vec4 vividSurface(vec2 uv) {
    vec4 parameters = vec4(g_Metallic, g_Roughness, 1.0, 0.0);
#if PBRMASKS
    vec4 packedValues = texSample2D(g_Texture2, uv);
#if METALLIC_MAP
    parameters.x = packedValues.x;
#endif
#if ROUGHNESS_MAP
    parameters.y = packedValues.y;
#endif
#if REFLECTION_MAP
    parameters.z = packedValues.z;
#endif
#if EMISSIVE_MAP
    parameters.w = packedValues.w;
#endif
#endif
    return parameters;
}

vec3 vividFinishSurface(vec3 color, vec4 surface, vec3 light, vec3 ambient) {
#if EMISSIVE_MAP
    vec3 emission = (g_EmissiveColor * color) * (surface.w * g_EmissiveBrightness);
    light = max(light, emission);
#endif
    return CombineLighting(light, ambient * color);
}

vec3 vividOverbright(vec3 color, float emission) {
#if HDR && (LIGHTING || REFLECTION) && EMISSIVE_MAP
    float extra = max(0.0, emission * (g_EmissiveBrightness - 1.0));
    color += (g_EmissiveColor * color) * extra;
#endif
    return color;
}
#endif
