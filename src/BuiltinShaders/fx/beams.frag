// [COMBO] {"combo":"BLENDMODE","default":31}
// [COMBO] {"combo":"RAYMODE","default":0}
// [COMBO] {"combo":"RAYCORNER","default":0}
// [COMBO] {"combo":"RENDERING","default":0}
// [COMBO] {"combo":"WRITEALPHA","default":0}
#include "common_blending.h"
#include "common_normal.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/noise"}
uniform sampler2D g_Texture2; // {"default":"gradient/gradient_iridescent","formatcombo":true,"require":{"RENDERING":1}}
uniform sampler2D g_Texture3; // {"mode":"opacitymask","combo":"MASK"}
uniform float g_Time;
uniform vec2 g_Scale; // {"material":"rayscale","default":"0.5 0.1"}
uniform float g_Speed; // {"material":"rayspeed","default":0.2}
uniform vec2 g_Feather; // {"material":"rayfeather","default":"0.05 0.2"}
uniform float g_Smoothness; // {"material":"raysmoothness","default":0.75}
uniform float g_Radius; // {"material":"rayradius","default":0.2}
uniform float g_StartAngle; // {"material":"rayzstartangle","default":0}
uniform float g_EndAngle; // {"material":"rayzzendangle","default":1}
uniform float g_NoiseScale; // {"material":"noisescale","default":1}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0.33}
uniform float g_Intensity; // {"material":"colorwintensity","default":1}
uniform float g_Exponent; // {"material":"colorwexponent","default":1}
uniform vec3 g_ColorRaysStart; // {"material":"colorastart","default":"1 1 1"}
uniform vec3 g_ColorRaysEnd; // {"material":"colorend","default":"0.5 0.8 1"}
varying vec4 v_Layer;
varying vec3 v_Ray;

float vividEdgeFade(float p, float margin) {
    return smoothstep(0.50001, 0.5 - margin, abs(p - 0.5));
}

vec2 vividRaySpace(vec2 p) {
#if RAYMODE == 1
    vec2 centered = p - 0.5;
    float azimuth = atan2(centered.y, centered.x) / 6.283185 + 0.5;
    float radius = smoothstep(g_Radius, 1.0, 2.0 * length(centered));
    return vec2(azimuth, (radius - 0.0001) * 1.00021);
#elif RAYMODE == 2
#if (RAYCORNER == 1 || RAYCORNER == 3)
    p.x = 1.0 - p.x;
#endif
#if (RAYCORNER == 2 || RAYCORNER == 3)
    p.y = 1.0 - p.y;
#endif
    float arc = atan2(p.y, p.x) / 6.283185 * 4.0;
    vec2 lookup = vec2(arc * 0.054111 * g_NoiseScale, 0.0);
    float jitter = texSample2D(g_Texture1, lookup).r * g_NoiseAmount - g_NoiseAmount * 0.5;
    return vec2(arc, smoothstep(g_Radius, 1.0, max(p.x, p.y) + jitter));
#else
    return p;
#endif
}

float vividRayNoise(vec2 p) {
    vec2 scale = g_Scale;
#if (RAYMODE == 1 || RAYMODE == 2)
    scale.x *= 4.0;
#endif
    float t = g_Time * g_Speed;
    vec2 coarse = p * (scale * vec2(0.054111, 0.003111)) + t * vec2(0.003, 0.000375111);
    vec2 fine = p * (scale * vec2(0.07333, 0.005967111)) - t * vec2(0.0047111, 0.0007399);
    float overlap = texSample2D(g_Texture1, coarse).r * texSample2D(g_Texture1, fine).r;
    float lower = (1.0 - g_Smoothness) * 0.29999;
    return smoothstep(lower, 0.3 + 0.7 * g_Smoothness, pow(overlap, g_Exponent));
}

vec3 vividRayTint(float distanceIn) {
#if RENDERING == 0
    return mix(g_ColorRaysStart, g_ColorRaysEnd, distanceIn);
#else
    vec3 gradient = texSample2D(g_Texture2, vec2(distanceIn, 0.0)).rgb;
#if TEX2FORMAT == FORMAT_R8 || TEX2FORMAT == FORMAT_RG88
    return gradient.rrr;
#else
    return gradient;
#endif
#endif
}

void main() {
    vec2 p = vividRaySpace(v_Ray.xy / v_Ray.z);
    float weight = step(0.0, v_Ray.z);
#if RAYMODE == 1
    weight *= smoothstep(g_StartAngle - 0.00001, g_StartAngle + g_Feather.x, p.x);
    weight *= smoothstep(g_EndAngle + 0.00001, g_EndAngle - g_Feather.x, p.x);
#else
    weight *= vividEdgeFade(p.x, g_Feather.x);
#endif
    weight *= vividEdgeFade(p.y, g_Feather.y);
    weight *= 1.0 - p.y;
#if MASK
    weight *= texSample2D(g_Texture3, v_Layer.zw).r;
#endif
    float light = vividRayNoise(p);
    float opacity = light * weight;
#if DIRECTDRAW
    vec4 base = CAST4(0.0);
#else
    vec4 base = texSample2D(g_Texture0, v_Layer.xy);
#endif
    vec3 color = vividRayTint(p.y) * g_Intensity;
    gl_FragColor.rgb = ApplyBlending(BLENDMODE, base.rgb, color, opacity);
#if WRITEALPHA
    gl_FragColor.a = opacity;
#else
    gl_FragColor.a = max(base.a, opacity);
#endif
}
