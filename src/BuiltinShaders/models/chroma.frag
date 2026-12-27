// [COMBO] {"combo":"TINTMASKALPHA","default":0}
#define VIVID_CHROMA 1
#include "models/pbr.h"
uniform sampler2D g_Texture8; // {"material":"noise","default":"util/noise"}
uniform vec4 g_Texture8Resolution;
uniform vec3 g_TintFront; // {"default":"1 1 1","material":"tintfront","type":"color"}
uniform vec3 g_TintBack; // {"default":"1 1 1","material":"tintback","type":"color"}
uniform float g_TintPigmentation; // {"material":"tintpigmentation","default":0.5}
uniform float g_TintExponent; // {"material":"tintwexponent","default":1.5}

vec3 vividAngleTint(vec3 base, float facing, float mask) {
#if TINTMASKALPHA
    vec3 tint = mix(g_TintBack, g_TintFront, pow(facing, g_TintExponent));
    return mix(base, base * tint, mask);
#else
    return base * mix(g_TintBack, g_TintFront, facing);
#endif
}

vec3 vividPigment(vec3 light, vec3 n, vec3 eye, float depth) {
    vec2 uv = ClipSpaceToScreenSpace(v_Projected) * (g_Screen.xy / g_Texture8Resolution.xy);
    vec3 pigment = texSample2D(g_Texture8, uv).rgb * 2.0 - 1.0;
    vec3 dir = reflect(pigment, eye);
    float variation = abs(sin(9.0 * depth * dot(dir, n)));
    variation *= variation * variation;
    float intensity = dot(light, vec3(0.299, 0.587, 0.114));
    return light + (variation - 0.25) * g_TintPigmentation * intensity;
}

#include "models/shade.h"
