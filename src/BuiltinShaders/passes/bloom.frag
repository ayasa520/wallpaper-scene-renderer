#include "passes/color.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform vec4 g_RenderVar0;
uniform vec2 g_TexelSize;
varying vec2 v_Uv;

vec3 vividBloomPair(vec2 offset) {
    return texSample2D(g_Texture1, v_Uv + offset).rgb +
           texSample2D(g_Texture1, v_Uv - offset).rgb;
}

void main() {
    vec3 scene = texSample2D(g_Texture0, v_Uv).rgb;
    vec3 glow = vividBloomPair(g_TexelSize);
    vec2 other = g_TexelSize * vec2(1.0, -1.0);
    glow += texSample2D(g_Texture1, v_Uv + other).rgb;
    glow += texSample2D(g_Texture1, v_Uv - other).rgb;
    glow *= 0.25;
#if DISPLAYHDR == 1
    vec3 lit = saturate(scene) + glow;
    float highlight = smoothstep(1.0, 5.0, dot(lit, vividLuminanceWeights()));
    vec3 outputRGB = vividDecodeSRGB(max(0.0, lit)) * (g_RenderVar0.x + highlight * g_RenderVar0.y);
#else
    vec3 lit = scene + glow;
#if COMBINEDBG == 1
    if (v_Uv.x >= 0.5 && v_Uv.y <= 0.5) lit = glow;
#endif
#if LINEAR == 1
    vec3 outputRGB = saturate(lit);
#else
    vec3 outputRGB = g_RenderVar0.x * saturate(vividDecodeSRGB(lit));
#endif
#endif
    gl_FragColor = vec4(outputRGB, 1.0);
}
