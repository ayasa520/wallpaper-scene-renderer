#ifndef VIVID_FRAGMENT_INCLUDED
#define VIVID_FRAGMENT_INCLUDED
#include "common_normal.h"

vec2 ClipSpaceToScreenSpace(vec3 clip) {
    vec2 ndc = clip.xy / clip.z;
#if SHADERVERSION >= 70
    return MapNDCToFrameBuffer(ndc);
#else
#ifdef HLSL
    ndc.y = -ndc.y;
#endif
    return (ndc * 0.5) + vec2(0.5, 0.5);
#endif
}

float ConvertSampleR8(vec4 rgba) { return rgba.r; }

vec4 SelectTextureFormatCustom(int kind, vec4 mono, vec4 pair, vec4 rgba) {
    if (kind == FORMAT_R8 || kind == FORMAT_R16F) return mono;
    if (kind == FORMAT_RG88 || kind == FORMAT_RG1616F) return pair;
    return rgba;
}

vec4 ConvertTextureFormat(int kind, vec4 data) {
    vec4 coverage = vec4(1.0, 1.0, 1.0, data.r);
    vec4 gray = vec4(data.rrr, data.g);
    return SelectTextureFormatCustom(kind, coverage, gray, data);
}

vec4 ConvertTexture0Format(vec4 data) {
#if TEX0FORMAT
    return ConvertTextureFormat(TEX0FORMAT, data);
#else
    return data;
#endif
}

void PrepareNativeBlending(inout vec4 rgba) {
#if NATIVEBLENDPREP == 3 || NATIVEBLENDPREP == 4
    rgba.rgb *= rgba.a;
#if NATIVEBLENDPREP == 4
    rgba.rgb += (1.0 - rgba.a) * 0.5;
#endif
#endif
}

float ComputeMaterialSpecularPower(float rough, float metal) {
    return mix(400.0, 250.0, metal) * (1.01 - rough);
}
float ComputeMaterialSpecularStrength(float rough, float metal) {
    return (1.0 - 0.9 * rough) * (0.5 + 0.5 * metal);
}

vec3 ComputeLight(vec3 n, vec3 toLight, vec3 rgb, float reach) {
    float distanceToLight = length(toLight);
    float fade = saturate((reach - distanceToLight) / reach);
    float front = saturate(dot(toLight / distanceToLight, n));
    return (front * rgb) * fade * fade;
}

vec3 ComputeLightSpecular(vec3 n, vec3 toLight, vec3 rgb, float reach, vec3 eye,
                         float power, float strength, float wrap, float metal,
                         inout vec3 highlights) {
    float len = length(toLight);
    vec3 l = toLight / len;
    float fade = saturate((reach - len) / reach);
    float halfDot = dot(normalize(eye + l), n);
    highlights += rgb * (pow(max(halfDot, 0.0), power) * strength * fade);

    float incidence = dot(l, n);
    float halfRange = 0.5 * incidence + 0.5;
    float diffuse = saturate(mix(incidence, halfRange, wrap));
    float edge = 1.0 - saturate(dot(n, eye));
    float gain = metal + metal;
    float rim = gain * pow(edge * pow(halfRange, 0.25), 6.0 - gain);
    return ((diffuse + rim) * rgb) * fade * fade;
}
#endif
