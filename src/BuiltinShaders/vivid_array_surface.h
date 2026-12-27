#ifndef VIVID_ARRAY_SURFACE_INCLUDED
#define VIVID_ARRAY_SURFACE_INCLUDED
uniform float g_Metallic; // {"default":0,"material":"metallic"}
uniform float g_Roughness; // {"default":0.7,"material":"roughness"}
#include "common_fragment.h"
#include "common_pbr.h"
#include "vivid_surface_maps.h"

#if LIGHTS_POINT
uniform vec4 g_LPoint_Origin[LIGHTS_POINT];
uniform vec4 g_LPoint_Color[LIGHTS_POINT];
#endif
#if LIGHTS_SPOT
uniform vec4 g_LSpot_Origin[LIGHTS_SPOT];
uniform vec4 g_LSpot_Direction[LIGHTS_SPOT];
uniform vec4 g_LSpot_Color[LIGHTS_SPOT];
#endif
#if LIGHTS_TUBE
uniform vec4 g_LTube_OriginA[LIGHTS_TUBE];
uniform vec4 g_LTube_OriginB[LIGHTS_TUBE];
uniform vec4 g_LTube_Color[LIGHTS_TUBE];
#endif
#if LIGHTS_DIRECTIONAL
uniform vec4 g_LDirectional_Direction[LIGHTS_DIRECTIONAL];
uniform vec4 g_LDirectional_Color[LIGHTS_DIRECTIONAL];
#endif
#include "common_pbr_legacy.h"

#if LIGHTING
vec3 vividShade(vec3 color, vec4 surface, vec3 position, vec3 n, vec3 toEye,
                vec3 specular, vec3 ambient) {
    vec3 dielectric = vec3(0.04, 0.04, 0.04);
    vec3 f0 = mix(dielectric, color, surface.x);
    vec3 direct = PerformLighting_Deprecated(position, color, n, toEye, specular,
                                             f0, surface.y, surface.x);
    return vividFinishSurface(color, surface, direct, ambient);
}
#endif
#endif
