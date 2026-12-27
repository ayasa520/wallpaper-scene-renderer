#include "common_fragment.h"
uniform vec4 g_LightsColorRadius[4];
uniform float g_Light; // {"material":"Light","default":0}
uniform float g_Roughness; // {"material":"Rough","default":0}
uniform float g_Metallic; // {"material":"Metal","default":0}
uniform sampler2D g_Texture0;
#if DIFFUSETINT
uniform vec3 g_TintColor; // {"material":"Color","type":"color","default":"1 1 1"}
uniform float g_TintAlpha; // {"material":"Alpha","default":0}
#endif
#if NORMALMAP || LIGHTMAP
uniform sampler2D g_Texture1;
#endif
#if NORMALMAP && LIGHTMAP
uniform sampler2D g_Texture2;
#endif
#if !NORMALMAP
varying vec3 v_Surface;
#endif
varying vec4 v_Uvs;
varying vec3 v_Sky;
varying vec3 v_Camera;
varying vec3 v_Key;
varying vec3 v_Fill;
varying vec3 v_Accent;
varying vec3 v_Back;
#if REFLECTION
uniform sampler2D g_Texture3;
#ifdef HLSL_SM30
uniform vec2 g_TexelSizeHalf;
#endif
varying vec3 v_Clip;
#endif

vec3 lightContribution(vec3 n, vec3 delta, vec4 lamp, inout vec3 gloss) {
    float exponent = ComputeMaterialSpecularPower(g_Roughness, g_Metallic);
    float intensity = ComputeMaterialSpecularStrength(g_Roughness, g_Metallic);
    return ComputeLightSpecular(n, delta, lamp.xyz, lamp.w, normalize(v_Camera),
                                exponent, intensity, g_Light, g_Metallic, gloss);
}

void main() {
#if NORMALMAP
    vec3 n = DecompressNormal(texSample2D(g_Texture1, v_Uvs.xy));
#else
    vec3 n = normalize(v_Surface);
#endif
#if LIGHTMAP && NORMALMAP
    vec3 visibility = texSample2D(g_Texture2, v_Uvs.zw).rgb;
#elif LIGHTMAP
    vec3 visibility = texSample2D(g_Texture1, v_Uvs.zw).rgb;
#else
    vec3 visibility = vec3(1.0, 1.0, 1.0);
#endif
    vec3 gloss = vec3(0.0, 0.0, 0.0);
    vec3 energy = lightContribution(n, v_Key, g_LightsColorRadius[0], gloss) * visibility;
    gloss *= visibility;
    energy += lightContribution(n, v_Fill, g_LightsColorRadius[1], gloss);
    energy += lightContribution(n, v_Accent, g_LightsColorRadius[2], gloss);
    energy += lightContribution(n, v_Back, g_LightsColorRadius[3], gloss);
    vec4 surface = texSample2D(g_Texture0, v_Uvs.xy);
#if DIFFUSETINT
    surface *= vec4(g_TintColor, g_TintAlpha);
#endif
#if DETAILINALPHA
    float detail = texSample2D(g_Texture0, 3.0 * v_Uvs.xy).a;
    surface.rgb *= 2.0 * detail;
#endif
    vec3 rgb = surface.rgb * (energy + v_Sky) + gloss;
#if REFLECTION
    vec2 uv = 0.5 * (v_Clip.xy / v_Clip.z) + 0.5 + 0.01 * n.xy;
#ifdef HLSL_SM30
    uv += g_TexelSizeHalf;
#endif
    rgb += 0.35 * texSample2D(g_Texture3, uv).rgb;
#endif
    gl_FragColor = vec4(rgb, surface.a);
}
