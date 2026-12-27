#ifndef VIVID_SOFT_BLEND_INCLUDED
#define VIVID_SOFT_BLEND_INCLUDED
#include "common_depth.h"
uniform float g_SoftBlendDistance; // {"material":"ui_editor_properties_soft_blend_distance","default":1,"require":{"SOFTBLENDING":1}}

float ComputeSoftBlend(vec4 clip) {
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = 0.5 + ndc.xy * 0.5;
#ifndef HLSL
    ndc.z = 0.5 + ndc.z * 0.5;
#endif
    float surface = texSample2D(SOFTBLEND_DEPTH_SAMPLER, uv).r;
    float gap = LinearizeSceneDepth(surface) - LinearizeSceneDepth(ndc.z);
    return saturate(gap / max(1e-4, g_SoftBlendDistance));
}
#endif
