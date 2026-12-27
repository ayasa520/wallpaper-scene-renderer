// [COMBO] {"combo":"VARIATION","default":0}
// [COMBO] {"combo":"MODE","default":0}
#include "common.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform vec2 u_Center; // {"material":"ui_editor_properties_center","default":"0.5 0.5"}
uniform float u_CenterFalloff; // {"material":"ui_editor_properties_center_falloff","default":1}
uniform float u_Strength; // {"material":"ui_editor_properties_strength","default":1}
uniform float u_Direction; // {"material":"ui_editor_properties_direction","default":1.57079632679,"conversion":"rad2deg"}
varying vec4 v_Layer;

vec2 vividLens(vec2 uv, float factor) {
    vec2 p = uv * 2.0 - 1.0;
    return (p * (1.0 + factor * dot(p, p))) * 0.5 + 0.5;
}

void main() {
    vec2 uv = v_Layer.xy;
    vec2 radial = uv - u_Center;
    vec2 a;
    vec2 b;
#if MODE == 3
    vec2 base = (uv - 0.5) * (1.0 - u_Strength * 0.0125) + 0.5;
    a = vividLens(base, 0.05 * u_Strength);
    b = vividLens(base, -0.02 * u_Strength);
#elif MODE == 1
    vec2 axis = vec2(-sin(u_Direction), cos(u_Direction));
    float fade = mix(1.0, abs(dot(axis, radial)) * 2.0, u_CenterFalloff);
    vec2 shift = axis * (u_Strength * 0.01 * fade);
    a = uv + shift;
    b = uv - shift;
#else
    float fade = mix(0.5 / (length(radial) + 0.0001), 1.0, u_CenterFalloff);
    float strength = u_Strength * 0.01 * fade;
#if MODE == 2
    a = u_Center + rotateVec2(radial, strength);
    b = u_Center + rotateVec2(radial, -strength);
#else
    a = uv + radial * strength;
    b = uv - radial * strength;
#endif
#endif
    vec4 original = texSample2D(g_Texture0, uv);
    vec3 plus = texSample2D(g_Texture0, a).rgb;
    vec3 minus = texSample2D(g_Texture0, b).rgb;
#if VARIATION == 1
    vec3 rgb = vec3(original.r, minus.g, plus.b);
#elif VARIATION == 2
    vec3 rgb = vec3(minus.r, plus.g, original.b);
#else
    vec3 rgb = vec3(plus.r, original.g, minus.b);
#endif
#if MASK
    rgb = mix(original.rgb, rgb, texSample2D(g_Texture1, v_Layer.zw).r);
#endif
    gl_FragColor = vec4(rgb, original.a);
}
