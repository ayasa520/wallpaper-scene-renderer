#ifndef VIVID_BRDF_INCLUDED
#define VIVID_BRDF_INCLUDED
#include "common.h"

vec3 PointSegmentDelta(vec3 position, vec3 start, vec3 end) {
    vec3 axis = end - start;
    float squaredLength = dot(axis, axis);
    if (squaredLength == 0.0) return start - position;
    float projection = saturate(dot(position - start, axis) / squaredLength);
    return (start + projection * axis) - position;
}

// GGX distribution and separable Schlick-Smith masking are shared by
// the fixed and generated light loops. Use the unshadowed dot products.
float Distribution_GGX(vec3 normal, vec3 halfway, float roughness) {
    float h = max(0.0, dot(halfway, normal));
    float alpha = roughness * roughness;
    float a2 = alpha * alpha;
    float shape = h * h * (a2 - 1.0) + 1.0;
    float denominator = (M_PI * shape) * shape;
    return a2 / denominator;
}

float Schlick_GGX(float cosine, float roughness) {
    float r = 1.0 + roughness;
    float k = r * r * 0.125;
    return cosine / (cosine * (1.0 - k) + k);
}

float GeoSmith(vec3 normal, vec3 eye, vec3 incoming, float roughness) {
    vec2 cosines = max(vec2(0.001, 0.001), vec2(dot(normal, eye), dot(normal, incoming)));
    return Schlick_GGX(cosines.x, roughness) * Schlick_GGX(cosines.y, roughness);
}

vec3 FresnelSchlick(float cosine, vec3 f0) {
    // Preserve the same evaluation for literal and dynamic powers.
    float weight = exp2(log2(max(0.001, 1.0 - cosine)) * 5.0);
    return f0 + (1.0 - f0) * weight;
}

vec3 vividLightingBase(vec3 ambient, vec3 direct) {
#if HDR
    return saturate(ambient + direct);
#else
    return ambient + direct;
#endif
}

vec3 vividHighlight(vec3 direct) {
#if HDR
    float intensity = length(direct);
    float exposure = 0.5 * saturate(intensity - 2.0) / max(intensity, 0.01);
    return direct * exposure;
#else
    return CAST3(0.0);
#endif
}

vec3 vividLitColor(vec3 ambient, vec3 direct) {
    return vividLightingBase(ambient, direct) + vividHighlight(direct);
}
#endif
