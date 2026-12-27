#ifndef TEX8FORMAT
#define TEX8FORMAT FORMAT_RGBA8888
#endif
// [COMBO] {"combo":"INSTANCECOUNT","default":13}
// [COMBO] {"combo":"RECEIVESSAO","default":0}
#define VIVID_FUR 1
#include "models/pbr.h"
uniform sampler2D g_Texture8; // {"default":"util/fur_voronoi","material":"fur","formatcombo":true}
uniform float g_FurDetail; // {"default":10,"material":"furdetail"}
uniform float g_FurOcclusion; // {"default":0.2,"material":"furocclusion"}
uniform float g_FurColorization; // {"default":0.5,"material":"furcolorization"}

vec3 vividFurMask(vec2 uv) {
    vec4 data = texSample2D(g_Texture8, uv * g_FurDetail);
    vec4 singleChannel = vec4(data.r, 0.5, 0.0, 1.0);
    return SelectTextureFormatCustom(TEX8FORMAT, singleChannel, vec4(data.rg, 0.0, 1.0), data).rgb;
}

vec3 vividStrandNormal(vec3 n, float pattern, float strength) {
    if (pattern <= 0.0) return n;
    vec3 seed = pattern * vec3(3.0, 7.0, 11.0) + vec3(0.0, 0.33, 0.67);
    vec3 shift = abs(2.0 * frac(seed) - 1.0) * 2.0 - 1.0;
    return normalize(n + shift * g_FurColorization * strength);
}

vec4 vividStrandColor(vec4 color, vec3 mask) {
    float transmission = 1.0 - color.a;
    float edge = max(transmission, saturate(2.0 * v_Shell));
#if TEX8FORMAT != FORMAT_R8
    float shift = sin(mask.g * 3.14 - 1.57) * g_FurColorization * color.a;
    color.rgb *= 1.0 + 0.5 * shift;
#endif
    float density = saturate(max(transmission, 1.0 - (v_Shell - mask.r)));
    color.rgb *= mix(1.0, density, g_FurOcclusion);
    color.rgb *= (1.0 - g_FurOcclusion) + edge * g_FurOcclusion;
    color.a = g_TintAlpha * step(v_Shell, mask.r);
    return color;
}

#include "models/shade.h"
