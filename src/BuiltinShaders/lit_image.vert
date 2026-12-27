attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec3 g_EyePosition;
uniform vec4 g_Texture2Resolution;
varying vec4 v_Uv;
varying vec3 v_World;
varying vec3 v_Normal;
varying vec3 v_Eye;
#if VIVID_PACKED_LIGHTS
uniform vec3 g_LightsPosition[4];
varying vec4 v_LampA;
varying vec4 v_LampB;
varying vec4 v_LampC;
#endif
#if NORMALMAP
#include "common_vertex.h"
varying vec3 v_U;
varying vec3 v_V;
#endif
#if PRELIGHTING
uniform mat4 g_AltModelMatrix;
uniform mat3 g_AltNormalModelMatrix;
uniform mat4 g_ModelViewProjectionMatrix;
#else
uniform mat4 g_ModelMatrix;
uniform mat3 g_NormalModelMatrix;
uniform mat4 g_ViewProjectionMatrix;
#endif

void main() {
    vec4 vertex = vec4(a_Position, 1.0);
    vec3 forward = vec3(0.0, 0.0, 1.0);
#if PRELIGHTING
    // The intermediate is drawn in layer coordinates, while lights continue
    // to see the position and normal of the final scene object.
    v_World = mul(vertex, g_AltModelMatrix).xyz;
    mat3 frame = g_AltNormalModelMatrix;
    gl_Position = mul(vertex, g_ModelViewProjectionMatrix);
#else
    vec4 world = mul(vertex, g_ModelMatrix);
    v_World = world.xyz;
    mat3 frame = g_NormalModelMatrix;
    gl_Position = mul(world, g_ViewProjectionMatrix);
#endif
    v_Normal = mul(forward, frame);
#if NORMALMAP
    vec3 u, v;
    BuildTangentSpace(frame, forward, vec4(1.0, 0.0, 0.0, 1.0), u, v);
    v_U = normalize(u);
    v_V = normalize(v);
    v_Normal = normalize(v_Normal);
#endif
#if VIVID_PACKED_LIGHTS
    vec3 offsets[4];
#if NORMALMAP
    mat3 basis = mat3(u, v, mul(forward, frame));
#endif
    [unroll] for (int index = 0; index < 4; ++index) {
        vec3 delta = g_LightsPosition[index] - v_World;
#if NORMALMAP
        offsets[index] = mul(basis, delta);
#else
        offsets[index] = delta;
#endif
    }
    v_LampA = vec4(offsets[0], offsets[3].x);
    v_LampB = vec4(offsets[1], offsets[3].y);
    v_LampC = vec4(offsets[2], offsets[3].z);
#else
    v_Eye = g_EyePosition - v_World;
#endif
    v_Uv.xy = a_TexCoord;
#if PBRMASKS
    v_Uv.zw = (a_TexCoord * g_Texture2Resolution.zw) / g_Texture2Resolution.xy;
#else
    v_Uv.zw = a_TexCoord;
#endif
}
