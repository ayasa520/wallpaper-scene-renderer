#include "common_normal.h"
varying vec4 v_Folds;
varying vec2 v_Uv;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2;
uniform float g_WaveStrength; // {"material":"Strength","default":0.5}
#if TINT
uniform vec3 g_Color1; // {"material":"color1","default":"0 0 0"}
uniform vec3 g_Color2; // {"material":"color2","default":"0 0 0"}
uniform vec3 g_Color3; // {"material":"color3","default":"1 1 1"}
#endif

vec3 fabricNormal() {
    vec2 lead = v_Folds.xy;
    vec2 trail = v_Folds.zw;
    float height = 1.0 - v_Uv.y;
    lead.x += (v_Uv.x - 0.5) * height * 3.0;
    lead.x += 2.0 * pow(v_Uv.y - 0.1, 3.0) * (v_Uv.x * v_Uv.x);
    trail.x -= (1.0 - v_Uv.x) * height * 2.0;
    vec3 coarse = DecompressNormal(texSample2D(g_Texture1, lead));
    vec3 fine = DecompressNormal(texSample2D(g_Texture1, trail));
    vec3 rest = vec3(0.0, 0.0, 1.0);
    return normalize(mix(rest, coarse * fine, g_WaveStrength));
}

vec3 pattern(vec2 uv, float fiber) {
    vec3 ink = texSample2D(g_Texture0, uv).rgb;
#if TINT
    vec3 base = mix(g_Color1, g_Color2, ink.r);
    vec3 dye = mix(base, g_Color3, ink.g);
    return dye * (ink.b * fiber) + 0.1 * fiber;
#else
    return ink;
#endif
}

void main() {
    vec3 n = fabricNormal();
    vec2 uv = v_Uv + 0.02 * n.xy;
    float fiber = texSample2D(g_Texture2, uv * 4.0).r;
    float diffuse = 0.2 + 0.5 * dot(n.xy, vec2(0.707, 0.707)) + 0.5;
    float sheen = diffuse + pow(diffuse, 5.0) * 0.5;
    float radiance = sheen + sheen * saturate(fiber * 2.0 - 1.0);
    gl_FragColor = vec4(pattern(uv, fiber) * radiance, 1.0);
}
