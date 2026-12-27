#ifndef VIVID_SURFACE_INCLUDED
#define VIVID_SURFACE_INCLUDED
uniform float g_Metallic; // {"default":0,"material":"metallic"}
uniform float g_Roughness; // {"default":0.7,"material":"roughness"}
#include "common_fragment.h"
#if SHADERVERSION < 70
#include "vivid_light_resources.h"
#endif
#include "common_pbr_2.h"
#include "vivid_surface_maps.h"
#if LIGHTING
#require LightingV1
#endif

vec3 vividShade(vec3 color, vec4 surface, vec3 position, vec3 n, vec3 toEye,
                vec3 specular, vec3 ambient) {
    vec3 light = vec3(0.0, 0.0, 0.0);
#if LIGHTING
    vec3 f0 = mix(vec3(0.04, 0.04, 0.04), color, surface.x);
    light = PerformLighting_V1(position, color, n, toEye, specular, f0, surface.y, surface.x);
#endif
    return vividFinishSurface(color, surface, light, ambient);
}
#endif
