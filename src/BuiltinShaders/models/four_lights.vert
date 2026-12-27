#include "common_vertex.h"
#include "models/four_lights.h"
uniform mat4 g_ModelMatrix;
uniform mat4 g_ViewProjectionMatrix;
uniform vec3 g_EyePosition;
uniform vec3 g_LightsPosition[4];
uniform vec3 g_LightAmbientColor;
uniform vec3 g_LightSkylightColor;
attribute vec3 a_Position;
attribute vec3 a_Normal;
attribute vec2 a_TexCoord;
#if NORMALMAP
attribute vec4 a_Tangent4;
#endif

void main() {
    vec4 position = mul(vec4(a_Position, 1.0), g_ModelMatrix);
    gl_Position = mul(position, g_ViewProjectionMatrix);
    v_Uv = a_TexCoord;
#if REFLECTION
    v_Clip = gl_Position.xyw;
#endif
    mat3 model = CAST3X3(g_ModelMatrix);
    vec3 axis = normalize(mul(a_Normal, model));
    v_Ambient = mix(g_LightSkylightColor, g_LightAmbientColor, 0.5 * axis.y + 0.5);
    v_Eye = g_EyePosition - position.xyz;
#if NORMALMAP
    mat3 basis = BuildTangentSpace(model, a_Normal, a_Tangent4);
#ifdef VERSION
    [unroll]
    for (int row = 0; row != 3; ++row) basis[row] = normalize(basis[row]);
#endif
    v_Eye = mul(basis, v_Eye);
#else
    v_Normal = axis;
#endif
    [unroll]
    for (int i = 0; i != 4; ++i) {
        vec3 delta = g_LightsPosition[i] - position.xyz;
#if NORMALMAP
        delta = mul(basis, delta);
#endif
        v_Lamps[i] = delta;
    }
}
