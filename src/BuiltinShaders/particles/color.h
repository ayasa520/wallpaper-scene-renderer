// [COMBO] {"combo":"FOG","default":1}
// [COMBO] {"combo":"AMBIENTLIGHTING","default":1,"require":{"LIGHTING":1}}
#include "common_fragment.h"
#include "common_fog.h"
#include "vivid_coverage.h"
#include "particles/interface.h"

uniform sampler2D g_Texture0; // {"default":"util/white"}
uniform float g_Overbright; // {"material":"ui_editor_properties_overbright","default":1}
#if CUTOUT
uniform float g_CutoutStart; // {"material":"ui_editor_properties_cutout_start","default":0.1}
uniform float g_CutoutEnd; // {"material":"ui_editor_properties_cutout_end","default":0.2}
uniform float g_CutoutOpacity; // {"material":"ui_editor_properties_cutout_opacity","default":1}
#endif
#if REFRACT || LIGHTING
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP","format":"normalmap","formatcombo":true}
#endif
#if SOFTBLENDING
uniform sampler2D g_Texture2; // {"hidden":true,"default":"_rt_FullDepthBuffer"}
#define SOFTBLEND_DEPTH_SAMPLER g_Texture2
#include "common_softblending.h"
#endif
#if REFRACT
uniform sampler2D g_Texture3; // {"hidden":true,"default":"_rt_FullFrameBuffer"}
#endif

#if LIGHTING
#if SHADERVERSION < 70
#if LIGHTS_SHADOW_MAPPING
uniform sampler2DComparison g_Texture4; // {"hidden":true,"default":"_rt_shadowAtlas"}
uniform vec4 g_Texture4Texel;
#define SHADOW_ATLAS_SAMPLER g_Texture4
#define SHADOW_ATLAS_TEXEL g_Texture4Texel
#endif
#if LIGHTS_COOKIE
uniform sampler2D g_Texture5; // {"hidden":true,"default":"_alias_lightCookie"}
#define COOKIE_SAMPLER g_Texture5
#endif
#endif
#if AMBIENTLIGHTING
uniform vec3 g_LightAmbientColor;
#endif
#if !VIVID_STRIP && !defined(NORMALMAP)
#undef DOUBLESIDEDLIGHTING
#define DOUBLESIDEDLIGHTING 1
#endif
#include "common_pbr_2.h"
#require LightingV1

vec3 vividParticleLight(vec3 base, vec3 surface) {
    vec3 eye = normalize(v_Eye.xyz);
    vec3 n = eye;
#if NORMALMAP
    vec3 u = v_Width;
#if VIVID_STRIP
    u = normalize(u);
#endif
    n = eye * surface.z + u * surface.x + cross(u, eye) * surface.y;
#endif
    vec3 direct = PerformLighting_V1(v_World, base, n, eye, CAST3(1.0), CAST3(0.04), 0.0, 0.0);
#if AMBIENTLIGHTING
    vec3 ambient = g_LightAmbientColor * base;
#else
    vec3 ambient = CAST3(0.0);
#endif
    return CombineLighting(direct, ambient);
}
#endif

vec4 vividParticleInk(vec2 uv) {
    return ConvertTexture0Format(texSample2D(g_Texture0, uv));
}

void main() {
#if SPRITESHEET && !VIVID_STRIP
    vec2 uv = v_Frames.xy;
    vec4 texel = vividParticleInk(uv);
#if SPRITESHEETBLEND
    texel = mix(texel, vividParticleInk(v_Frames.zw), v_MixFade.x);
#endif
    float fade = v_MixFade.y;
#else
    vec2 uv = v_TexFade.xy;
    vec4 texel = vividParticleInk(uv);
    float fade = v_TexFade.z;
#endif
    vec4 pigment = texel * v_Color;
#if VIVID_STRIP
    pigment.rgb *= g_Overbright;
#endif
#if (LIGHTING || REFRACT) && NORMALMAP
    vec4 surface = DecompressNormalWithMask(texSample2D(g_Texture1, uv));
#else
    vec4 surface = vec4(0.0, 0.0, 1.0, 0.0);
#endif
#if LIGHTING
    pigment.rgb = vividParticleLight(pigment.rgb, surface.xyz);
#endif
#if REFRACT
    vec2 screenUV = (v_Screen.xy / v_Screen.w) * 0.5 + 0.5;
#if NORMALMAP
    vec2 delta = v_Bend.xy * surface.x + v_Bend.zw * surface.y;
    screenUV += delta * (surface.a * v_Color.a);
#endif
    pigment.rgb *= texSample2D(g_Texture3, screenUV).rgb;
#endif
#if !VIVID_STRIP
    pigment.rgb *= g_Overbright;
#endif
#if CUTOUT
    pigment.a = smoothstep(g_CutoutStart, g_CutoutEnd, pigment.a) * g_CutoutOpacity;
#endif
#if FOG_DIST || FOG_HEIGHT
    vec2 fog = CalculateFogPixelState(length(v_Eye.xyz), v_Eye.w);
    pigment.rgb = ApplyFog(pigment.rgb, fog);
    pigment.a = ApplyFogAlpha(pigment.a, fog);
#endif
#if GS_ENABLED
    pigment.a *= smoothstep(0.0, 1.0, fade);
#endif
#if SOFTBLENDING
    pigment.a *= ComputeSoftBlend(v_Screen);
#endif
#if NATIVEBLENDPREP == 2
    pigment.a = vividCoverage(pigment.a);
#endif
    PrepareNativeBlending(pigment);
    gl_FragColor = pigment;
}
