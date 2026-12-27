#ifndef VIVID_LEGACY_SURFACE_INCLUDED
#define VIVID_LEGACY_SURFACE_INCLUDED
#include "vivid_brdf.h"

vec3 vividLegacyIncidence(float cosine) {
#ifdef GRADIENT_SAMPLER
    vec2 uv = vec2(max(0.0, cosine * 0.5 + 0.5), 0.0);
    vec3 curve = texSample2D(GRADIENT_SAMPLER, uv).rgb;
#if TEX4FORMAT == FORMAT_R8 || TEX4FORMAT == FORMAT_RG88
    curve = curve.rrr;
#endif
    return curve;
#else
    return CAST3(max(0.0, cosine));
#endif
}

vec3 ComputePBRLight(vec3 normal, vec3 offset, vec3 eye, vec3 albedo,
                     vec3 flux, vec3 f0, float roughness, float metal) {
    float radius = length(offset);
    vec3 incoming = offset / radius;
    vec3 halfway = normalize(eye + incoming);
    float facing = max(0.0, dot(normal, eye));
    vec3 incidence = vividLegacyIncidence(dot(normal, incoming));
#if RIMLIGHTING
    float rim = pow(1.0 - facing, RIM_LIGHTING_EXPONENT) * RIM_LIGHTING_AMOUNT;
    rim = (rim * incidence.x) * step(0.01, flux.x + flux.y + flux.z);
    incidence = max(incidence, CAST3(rim));
    metal -= saturate(rim);
#endif
    vec3 specularTint = FresnelSchlick(max(0.0, dot(halfway, eye)), f0);
    float reflection = Distribution_GGX(normal, halfway, roughness)
                     * GeoSmith(normal, eye, incoming, roughness);
    vec3 projected = max(CAST3(0.001), (4.0 * facing) * incidence);
    vec3 diffuse = (1.0 - metal) * (1.0 - specularTint) * albedo / M_PI;
    vec3 brdf = diffuse + reflection * specularTint / projected;
    return brdf * (flux / (radius * radius)) * incidence;
}

vec3 CombineLighting(vec3 incident, vec3 indirect) {
    return vividLitColor(indirect, incident);
}
#endif
