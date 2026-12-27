#include "common_fragment.h"
#include "models/four_lights.h"
uniform vec4 g_LightsColorRadius[4];
uniform float g_Metallic; // {"default":0,"material":"Metal"}
uniform float g_Roughness; // {"default":0,"material":"Rough"}
uniform float g_Light; // {"default":0,"material":"Light"}
uniform float g_Brightness; // {"default":1,"material":"Brigtness"}
uniform vec3 g_TintColor; // {"default":"1 1 1","type":"color","material":"Color"}
uniform float g_TintAlpha; // {"default":1,"material":"Alpha"}
uniform sampler2D g_Texture0; // {"default":"util/white"}
uniform sampler2D g_Texture1; // {"format":"normalmap","combo":"NORMALMAP","formatcombo":true}
uniform sampler2D g_Texture2; // {"hidden":true,"default":"_rt_Reflection"}
#if REFLECTION
uniform vec2 g_TexelSizeHalf;
#endif

void main() {
    vec4 base = texSample2D(g_Texture0, v_Uv) * vec4(g_TintColor, g_TintAlpha);
#if DETAILINALPHA
    base.rgb *= 2.0 * texSample2D(g_Texture0, v_Uv * 3.0).a;
#endif
#if NORMALMAP
    vec3 n = DecompressNormal(texSample2D(g_Texture1, v_Uv));
#else
    vec3 n = normalize(v_Normal);
#endif
    vec3 eye = normalize(v_Eye);
    float gloss = ComputeMaterialSpecularPower(g_Roughness, g_Metallic);
    float gain = ComputeMaterialSpecularStrength(g_Roughness, g_Metallic);
    vec3 shine = CAST3(0.0);
    vec3 light = CAST3(0.0);
    [unroll]
    for (int i = 0; i < 4; ++i) {
        vec4 lamp = g_LightsColorRadius[i];
        light += ComputeLightSpecular(n, v_Lamps[i], lamp.rgb, lamp.w, eye,
                                      gloss, gain, g_Light, g_Metallic, shine);
    }
    vec3 rgb = base.rgb * (light + v_Ambient) + shine;
#if REFLECTION
    vec2 uv = 0.5 + 0.5 * (v_Clip.xy / v_Clip.z);
#ifdef HLSL_SM30
    uv += g_TexelSizeHalf;
#endif
    rgb += 0.35 * texSample2D(g_Texture2, uv + n.xy * 0.01).rgb;
#endif
#if HDR
    rgb *= g_Brightness;
#endif
    gl_FragColor = vec4(rgb, base.a);
}
