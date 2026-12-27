#ifndef VIVID_SURFACE_LIGHTING
#define VIVID_SURFACE_LIGHTING
#include "vivid_brdf.h"
#include "vivid_cube.h"

// Shadow rectangles are addressed in atlas UV units. For directional
// lights the fourth coordinate tells the cascade selector to try the
// next rectangle, while perspective lights use homogeneous division.
vec4 CalculateProjectedCoordsCascades(vec3 world, mat4 matrix) {
    vec4 p = mul(vec4(world, 1.0), matrix);
    bool outside = max(abs(p.x), abs(p.y)) >= 0.99;
#if REVERSEDEPTH
    outside = outside || p.z <= 0.01;
#else
    outside = outside || p.z >= 0.99;
#endif
    vec2 uv = 0.5 * p.xy + 0.5;
    return vec4(uv.x, 1.0 - uv.y, p.z, outside ? 1.0 : 0.0);
}

vec3 CalculateProjectedCoords(vec3 world, mat4 matrix) {
    vec4 p = mul(vec4(world, 1.0), matrix);
    vec3 ndc = p.xyz / p.w;
    vec2 uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
    if (p.w <= 0.0) uv.y = 2.0;
    return vec3(uv, ndc.z);
}

vec3 CalculateDirectionalShadowProjectedDelta(vec3 delta, mat4 matrix) {
    vec3 direction = mul(vec4(delta, 0.0), matrix).xyz;
    return direction * vec3(0.5, -0.5, 1.0);
}

#define SHADOW_CASCADE_LAST_FADE_FRACTION 0.1
float CalculateLastShadowCascadeFade(vec2 uv) {
    vec2 distance = abs(2.0 * uv - 1.0);
    return smoothstep(0.99 - SHADOW_CASCADE_LAST_FADE_FRACTION, 0.99, max(distance.x, distance.y));
}

#if LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY
float PerformFixedShadowMapping(vec3 samplePosition) {
#if LIGHTS_SHADOW_MAPPING_QUALITY == 1
    return texSample2DCompare(VIVID_SHADOW_MAP, samplePosition.xy, samplePosition.z).r;
#else
    float sum = 0.0;
    [unroll]
    for (int tap = 0; tap < 9; ++tap) {
        vec2 shift = vec2(float(tap % 3 - 1), float(tap / 3 - 1));
        float scale = tap % 2 == 0 ? 0.81616 : 1.02323;
        vec2 uv = samplePosition.xy + shift * (VIVID_SHADOW_TEXEL.xy * scale);
        sum += texSample2DCompare(VIVID_SHADOW_MAP, uv, samplePosition.z).r;
    }
    return sum / 9.0;
#endif
}
#endif

#if RIMLIGHTING
#ifndef RIM_LIGHTING_AMOUNT
uniform float g_RimAmount; // {"default":2,"material":"rimamount"}
#define RIM_LIGHTING_AMOUNT g_RimAmount
#endif
#ifndef RIM_LIGHTING_EXPONENT
uniform float g_RimExponent; // {"default":4,"material":"rimexponent"}
#define RIM_LIGHTING_EXPONENT g_RimExponent
#endif
#endif

float GetShadowLightNormalFactor(vec3 n, vec3 l) {
    float facing = dot(n, l);
#if DOUBLESIDEDLIGHTING
    facing = abs(facing);
#endif
#ifdef LIGHTING_NORMAL_FACTOR
    facing = mix(facing, 1.0, LIGHTING_NORMAL_FACTOR);
#endif
    return facing;
}

vec3 vividRadiance(vec3 normal, vec3 towardLight, vec3 eye, vec3 albedo, vec3 power,
                   float attenuation, vec3 highlight, vec3 f0, float roughness, float metal,
                   float visibility, float nl, bool directional) {
    // Keep the half vector as one normalization. An explicit chain of
    // fused multiplies can move narrow GGX highlights between pixels.
    vec3 bisector = normalize(eye + towardLight);
    float nv = dot(normal, eye);
    float distribution = Distribution_GGX(normal, bisector, roughness);
    float geometry = GeoSmith(normal, eye, towardLight, roughness);
    vec3 fresnel = FresnelSchlick(max(0.0, dot(bisector, eye)), f0);
#ifdef GRADIENT_SAMPLER
    vec2 rampUV = vec2(max(0.0, min(visibility, nl) * 0.5 + 0.5), 0.0);
    vec3 incident = texSample2DLod(GRADIENT_SAMPLER, rampUV, 0.0).rgb;
#if TEX4FORMAT == FORMAT_R8 || TEX4FORMAT == FORMAT_RG88
    incident = incident.rrr;
#endif
#else
    vec3 incident = CAST3(max(0.0, nl * visibility));
#endif
#if RIMLIGHTING
    float edge = pow(1.0 - max(nv, 0.0), RIM_LIGHTING_EXPONENT);
    float boost = visibility * edge * RIM_LIGHTING_AMOUNT * incident.x * step(0.001, power.r + power.g + power.b);
    incident = max(incident, boost);
    // Directional rim light also restores diffuse response at grazing angles.
    if (directional) metal -= saturate(boost);
#endif
    vec3 diffuse = ((1.0 - metal) * (1.0 - fresnel)) * albedo / M_PI;
    vec3 divisor = max(0.001, 4.0 * max(0.0, nv) * incident);
    vec3 reflection = (visibility * distribution * geometry) * fresnel / divisor;
    // Keep the projected light and distance falloff together even when
    // the color includes a per-pixel cone or cookie.
    vec3 flux = power * attenuation;
    return (diffuse + reflection * highlight) * flux * incident;
}

// Callers with a shadow test can reuse the normalized direction, distance
// and incidence from the test. Unshadowed passes supply the raw offset.
vec3 ComputePBRLightShadow(vec3 n, vec3 direction, vec3 view, vec3 base, vec3 power,
                           float range, float falloff, vec3 gloss, vec3 f0,
                           float roughness, float metal, float shadow, float distanceToLight,
                           float nl) {
    float relative = saturate(1.0 - distanceToLight / range);
    float attenuation = exp2(log2(relative + 1.17549435e-38) * falloff);
    return vividRadiance(n, direction, view, base, power, attenuation,
                         gloss, f0, roughness, metal, shadow, nl, false);
}

vec3 ComputePBRLightShadow(vec3 n, vec3 offset, vec3 view, vec3 base, vec3 power,
                           float range, float falloff, vec3 gloss, vec3 f0,
                           float roughness, float metal, float shadow) {
    float d = length(offset);
    vec3 direction = offset / d;
    return ComputePBRLightShadow(n, direction, view, base, power, range, falloff, gloss, f0,
                                roughness, metal, shadow, d, GetShadowLightNormalFactor(n, direction));
}

vec3 ComputePBRLightShadowInfinite(vec3 n, vec3 direction, vec3 view, vec3 base,
                                   vec3 power, vec3 gloss, vec3 f0, float roughness,
                                   float metal, float shadow, float nl) {
    return vividRadiance(n, direction, view, base, power, 1.0, gloss, f0, roughness, metal,
                         shadow, nl, true);
}

vec3 ComputePBRLightShadowInfinite(vec3 n, vec3 incomingDirection, vec3 view, vec3 base,
                                   vec3 power, vec3 gloss, vec3 f0,
                                   float roughness, float metal, float shadow) {
    return ComputePBRLightShadowInfinite(n, incomingDirection, view, base, power, gloss, f0,
                                        roughness, metal, shadow,
                                        GetShadowLightNormalFactor(n, incomingDirection));
}

#endif
