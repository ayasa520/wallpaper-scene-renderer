// [COMBO] {"default":1,"combo":"LIGHTING"}
uniform sampler2D g_Texture0; // {"default":"util/white","material":"albedo"}
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP","format":"normalmap"}
#include "vivid_surface.h"
#include "vivid_coverage.h"
uniform vec3 g_TintColor; // {"default":"1 1 1","material":"color","type":"color"}
uniform float g_TintAlpha; // {"default":1,"material":"alpha"}
uniform float g_Brightness; // {"default":1,"material":"brightness"}
varying vec2 v_Uv;
#if LIGHTING || REFLECTION
varying vec3 v_Ambient;
varying vec3 v_Normal;
varying vec3 v_World;
varying vec3 v_Eye;
#if NORMALMAP
varying vec3 v_Tangent;
varying vec3 v_Bitangent;
#endif
#endif

#if REFLECTION
varying vec3 v_Projected;
#include "base/model_fragment_v1.h"
uniform float g_Reflectivity; // {"default":1,"material":"reflectivity"}
uniform sampler2D g_Texture3; // {"default":"_rt_MipMappedFrameBuffer","hidden":true}
uniform float g_Texture3MipMapInfo;
#endif

void main() {
    vec4 sampleColor = texSample2D(g_Texture0, v_Uv);
    vec3 tint = sampleColor.rgb * g_TintColor;
#if TINTMASKALPHA
    float peak = max(max(sampleColor.r, sampleColor.g), sampleColor.b);
    tint = mix(sampleColor.rgb, peak * g_TintColor, sampleColor.a);
    sampleColor.a = 1.0;
#endif
    vec4 parameters = vividSurface(v_Uv);
    vec3 neutral = vec3(1.0, 1.0, 1.0);
#if LIGHTING || REFLECTION
    vec3 toEye = v_Eye / length(v_Eye);
#if NORMALMAP
    vec3 local = DecompressNormal(texSample2D(g_Texture1, v_Uv));
    vec3 normal = mul(local, mat3(v_Tangent, v_Bitangent, v_Normal));
#else
    vec3 normal = normalize(v_Normal);
#endif
#if LIGHTING
    vec3 ambient = v_Ambient;
#else
    vec3 ambient = neutral;
#endif
    tint = vividShade(tint, parameters, v_World, normal, toEye, neutral, ambient);
#if REFLECTION
    tint += ApplyReflection(MAKE_SAMPLER2D_ARGUMENT(g_Texture3), g_Texture3MipMapInfo,
                            g_Reflectivity * parameters.z, parameters.y, parameters.x,
                            v_Projected, normal, toEye);
#endif
#else
    tint = vividShade(tint, parameters, neutral, neutral, neutral, neutral, neutral);
#endif
#if HDR
    tint *= g_Brightness;
#endif
    gl_FragColor = vec4(vividOverbright(tint, parameters.w), sampleColor.a * g_TintAlpha);
    ApplyAlphaToCoverage(gl_FragColor.a);
    PrepareNativeBlending(gl_FragColor);
}
