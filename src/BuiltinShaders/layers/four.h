#include "common_pbr.h"
#if LIGHTING
uniform vec4 g_LightsColorPremultiplied[3];

vec3 vividPackedLight(vec3 n, vec3 base, vec4 surface) {
    vec3 f0 = mix(vec3(0.04, 0.04, 0.04), base, surface.x);
    vec3 eye = vec3(0.0, 0.0, 1.0);
    // The fourth lamp occupies the unused W components of the first three.
    vec3 offsets[4] = { v_LampA.xyz, v_LampB.xyz, v_LampC.xyz,
                        vec3(v_LampA.w, v_LampB.w, v_LampC.w) };
    vec4 a = g_LightsColorPremultiplied[0];
    vec4 b = g_LightsColorPremultiplied[1];
    vec4 c = g_LightsColorPremultiplied[2];
    vec3 powers[4] = { a.xyz, b.xyz, c.xyz, vec3(a.w, b.w, c.w) };
    vec3 light = vec3(0.0, 0.0, 0.0);
    [unroll] for (int i = 0; i < 4; ++i) {
        light += ComputePBRLight(n, offsets[i], eye, base, powers[i], f0, surface.y, surface.x);
    }
    return light;
}
#endif
