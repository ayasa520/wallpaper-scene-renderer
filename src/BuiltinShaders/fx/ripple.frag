// [COMBO] {"combo":"SHADING","default":0}
#include "common.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform float g_RippleStrength; // {"material":"ripplestrength","default":1}
uniform float g_ShadingDirection; // {"material":"shadingdirection","default":0,"conversion":"rad2deg"}
uniform float g_ShadingAmount; // {"material":"shadingamount","default":1}
uniform vec3 g_ShadingLow; // {"material":"shadingtintlow","default":"0 0 0","type":"color"}
uniform vec3 g_ShadingHigh; // {"material":"shadingtinthigh","default":"1 1 1","type":"color"}
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

void main() {
    vec2 waveUV = v_Uv;
    float inside = 1.0;
#if PERSPECTIVE == 1
    waveUV = v_Mapped.xy / v_Mapped.z;
    vec2 mask = step(abs(waveUV - 0.5), CAST2(0.5));
    inside = mask.x * mask.y;
#endif
    vec4 wave = texSample2D(g_Texture0, waveUV);
    wave *= wave;
    vec2 slope = wave.xy - wave.zw;
    vec2 uv = v_Uv + slope * (-0.1 * g_RippleStrength * inside);
    vec4 color = texSample2D(g_Texture1, uv);
#if SHADING
    vec2 axis = rotateVec2(vec2(0.0, -1.0), g_ShadingDirection);
    float light = dot(axis, slope / max(1.0, length(slope)));
    vec3 tint = mix(g_ShadingLow, 1.0 + g_ShadingHigh, light * 0.5 + 0.5);
    color.rgb = mix(color.rgb, color.rgb * tint, abs(light * g_ShadingAmount) * inside);
#endif
    gl_FragColor = color;
}
