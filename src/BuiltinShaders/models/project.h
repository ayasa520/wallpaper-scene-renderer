#include "models/links.h"
uniform mat4 g_ViewProjectionMatrix;
#if !VIVID_BILLBOARD
uniform vec3 g_EyePosition;
#endif
attribute vec2 a_TexCoord;
#if VIVID_BILLBOARD && PBRMASKS
uniform vec4 g_Texture2Resolution;
#endif
#if VERTEXCOLOR
attribute vec4 a_Color4u;
#endif
#if UVSCROLLING
uniform float g_Time;
uniform vec2 u_UVScrollSpeed; // {"default":"0 0","material":"uvscrollspeed"}
#endif

void vividWriteMesh(vec4 position, vec3 normal) {
    gl_Position = mul(position, g_ViewProjectionMatrix);
    v_EyeHeight = vec4(g_EyePosition - position.xyz, position.y);
    v_Uv = a_TexCoord;
#if UVSCROLLING
    v_Uv += g_Time * u_UVScrollSpeed;
#endif
#if VIVID_BILLBOARD && PBRMASKS
    v_MaskUv = v_Uv * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
#if SOFTBLENDING
    v_Depth = gl_Position;
#ifdef HLSL
    v_Depth.y *= -1.0;
#endif
#endif
#if LIGHTING || REFLECTION || VIVID_CHROMA
    v_Normal = normal;
    v_World = position.xyz;
#endif
#if REFLECTION || SCENESSAO || VIVID_CHROMA
    v_Projected = gl_Position.xyw;
#endif
#if VERTEXCOLOR
    v_Ambient = a_Color4u;
#elif LIGHTING
    vec3 light = mix(g_LightSkylightColor, g_LightAmbientColor, normal.y * 0.5 + 0.5);
#if VIVID_BILLBOARD
    light = mix(light, g_LightAmbientColor, saturate(g_RenderVar0.x));
#endif
    v_Ambient = vec4(light, 1.0);
#endif
}
