// [COMBO] {"combo":"LIGHTING","default":0}
// [COMBO] {"combo":"REFLECTION","default":0}
#include "common_blending.h"
#include "vivid_coverage.h"
#if VIVID_HAZE
#include "common_fog.h"
#endif
uniform sampler2D g_Texture0; // {"material":"albedo"}
#if VIVID_LAYER_VERSION == 2 && !defined(VERSION)
uniform float g_Brightness; // {"material":"Brightness","default":1}
uniform float g_UserAlpha; // {"material":"Alpha","default":1}
#else
uniform vec4 g_Color4;
#endif
#if VIVID_PATH && !PRELIGHTING
uniform vec2 g_PathDeformationReveal; // {"material":"pathdeformationreveal","default":"-1 0","hidden":true}
#endif
#if LIGHTING
uniform vec3 g_LightAmbientColor;
uniform vec3 g_SpecularTint; // {"type":"color","default":"1 1 1","material":"speculartint"}
#endif
#if NORMALMAP
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP","format":"rg88","formatcombo":true,"mode":"normal"}
#endif
#if BLENDMODE
uniform sampler2D g_Texture4; // {"hidden":true,"default":"_rt_FullFrameBuffer"}
#endif
#if CLIPPINGTARGET || CLIPPINGCOMPOSE
uniform sampler2D g_Texture8; // {"hidden":true}
#endif

#if VIVID_MIRROR
uniform mat4 g_ViewProjectionMatrix;
uniform sampler2D g_Texture3; // {"hidden":true,"default":"_rt_MipMappedFrameBuffer"}
uniform float g_Texture3MipMapInfo;
uniform float g_Reflectivity; // {"material":"reflectivity","default":1}
uniform float g_ReflectivityDistance; // {"material":"reflectivitydistance","default":4,"hidden":true}
uniform vec3 g_Screen;

vec3 vividLayerMirror(vec3 n, vec3 view, vec4 parameters, inout vec2 uv) {
    float facing = max(0.001, dot(n, view));
#if PLATFORM_ANDROID
    vec2 scale = vec2(0.25 / g_Screen.z, 0.25);
#else
    vec2 scale = vec2(0.15, 0.15 * g_Screen.z);
#endif
#if VIVID_LAYER_VERSION == 2
    vec2 slope = normalize(n.xy) * scale;
    uv += (normalize(v_U.xy) * slope.x + normalize(v_V.xy) * slope.y) * facing;
#else
    vec3 screenNormal = normalize(mul(n, CAST3X3(g_ViewProjectionMatrix)));
    screenNormal.y *= -1.0;
#if VIVID_LAYER_VERSION == 3
    float reach = 4.0;
#else
    float reach = g_ReflectivityDistance;
#endif
    uv += screenNormal.xy * scale * pow(facing, 4.0) * reach;
#endif
    vec3 reflected = texSample2DLod(g_Texture3, uv, parameters.y * g_Texture3MipMapInfo).rgb;
    reflected *= (1.0 - facing) * (g_Reflectivity * parameters.z);
    vec3 shine = saturate(pow(max(reflected, 0.001), CAST3(2.0 - parameters.x)));
#if VIVID_LAYER_VERSION == 2
    return shine;
#else
    return shine * facing;
#endif
}
#endif

#if LIGHTING
vec3 vividLayerLighting(vec3 base, vec3 n, vec3 view, vec4 surface) {
#if VIVID_LAYER_VERSION == 2
    vec3 direct = vividPackedLight(n, base, surface);
    return vividFinishSurface(base, surface, direct, max(g_LightAmbientColor, CAST3(0.001)));
#elif VIVID_RECEIVER
    vec3 f0 = mix(CAST3(0.04), base, surface.x);
    vec3 direct = PerformLighting_V1(v_World, v_Receiver.xyz, v_Receiver.w, base, n, view,
                                     g_SpecularTint, f0, surface.y, surface.x);
    return vividFinishSurface(base, surface, direct, g_LightAmbientColor);
#else
    return vividShade(base, surface, v_World, n, view, g_SpecularTint, g_LightAmbientColor);
#endif
}
#endif

void main() {
    vec4 base = texSample2D(g_Texture0, v_Uv.xy);
#if VIVID_LAYER_VERSION == 2 && !defined(VERSION)
    base *= vec4(g_Brightness, g_Brightness, g_Brightness, g_UserAlpha);
#else
    base *= g_Color4;
#endif
#if VIVID_PATH && !PRELIGHTING
    clip(v_Arc);
    if (g_PathDeformationReveal.x >= 0.0) {
        float left = g_PathDeformationReveal.x - v_Arc;
        clip(left);
        if (g_PathDeformationReveal.y > 0.0)
            base.a *= smoothstep(0.0, g_PathDeformationReveal.y, left);
    }
#endif
#if VIVID_SCREEN
    vec2 uv = ClipSpaceToScreenSpace(v_Projected);
#endif
#if VIVID_LIT
    vec4 properties = vividSurface(v_Uv.zw);
#if VIVID_LAYER_VERSION == 2 || SCENE_ORTHO
    vec3 view = vec3(0.0, 0.0, 1.0);
#else
    vec3 view = normalize(v_Sight.xyz);
#endif
#if NORMALMAP
    vec3 n = vividLayerNormal(texSample2D(g_Texture1, v_Uv.xy).rg);
#if VIVID_LAYER_VERSION >= 3
    n = mul(n, mat3(v_U, v_V, v_Normal));
#if VIVID_PATH
    n = normalize(n);
#endif
#endif
#else
    vec3 n = normalize(v_Normal);
#endif
#if LIGHTING
    base.rgb = vividLayerLighting(base.rgb, n, view, properties);
#endif
#if VIVID_MIRROR
    base.rgb += vividLayerMirror(n, view, properties, uv);
#endif
    base.rgb = vividOverbright(base.rgb, properties.w);
#endif
#if SKINNING_ALPHA || MORPHING
    base.a *= v_Opacity;
#endif
#if VERTEXCOLOR && VIVID_LAYER_VERSION >= 3
    base *= v_Paint;
#endif
#if BLENDMODE
#if VIVID_LAYER_VERSION == 2
    uv = ClipSpaceToScreenSpace(v_Composite);
#endif
    vec4 under = texSample2D(g_Texture4, uv);
    base = vec4(ApplyBlending(BLENDMODE, under.rgb, base.rgb, base.a), under.a);
#endif
#if VIVID_HAZE
    base.rgb = ApplyFog(base.rgb, CalculateFogPixelState(length(v_Sight.xyz), v_Sight.w));
#endif
#if CLIPPINGTARGET
    base.a *= texSample2D(g_Texture8, uv).r;
#endif
#if CLIPPINGCOMPOSE
    vec4 over = texSample2D(g_Texture8, uv);
    base.rgb = mix(base.rgb, over.rgb, over.a);
#endif
#if NATIVEBLENDPREP == 2 && VIVID_LAYER_VERSION == 3
    base.a = vividCoverage(base.a);
#elif VIVID_LAYER_VERSION == 4
    ApplyAlphaToCoverage(base.a);
#endif
    gl_FragColor = base;
}
