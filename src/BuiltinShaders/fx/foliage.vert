#include "fx/breeze.h"
uniform float g_Strength; // {"material":"strength","default":0.4}
uniform float g_Speed; // {"material":"speed","default":1}
uniform float g_Phase; // {"material":"phase","default":0}
uniform vec2 g_DirectionWeights; // {"material":"directionweights","default":"1 0.2"}
uniform vec4 g_CornerWeights; // {"material":"cornerweights","default":"1 1 0 0"}
uniform vec2 g_Bounds; // {"material":"bounds","default":"0 1"}
uniform float g_NoiseScale; // {"material":"scale","default":0.05}
uniform float g_Ratio; // {"material":"ratio","default":0.3}
uniform float g_Direction; // {"material":"scrolldirection","default":0}
#if MODE == 0
varying vec4 v_Field;
varying vec3 v_Sway;
uniform vec4 g_Texture0Resolution;
#include "fx/layer.h"
#else
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec4 v_Layer;
#endif

float vividCornerWeight(vec2 uv) {
    vec2 inv = 1.0 - uv;
    vec4 values = g_CornerWeights * vec4(inv.x, uv.x, uv.x, inv.x);
    vec4 corners = values * vec4(inv.yy, uv.yy);
    return saturate(corners.x + corners.y + corners.z + corners.w);
}

void main() {
#if MODE == 0
    gl_Position = vividLayerVertex();
    float aspect = g_Texture0Resolution.z / g_Texture0Resolution.w * g_Ratio;
    vec2 basis = rotateVec2(vec2(1.0 / aspect, aspect), g_Direction);
    v_Field = vec4(a_TexCoord * g_NoiseScale, basis);
    v_Sway = vec3(rotateVec2(a_TexCoord, g_Direction), g_Strength * g_Strength * 0.005);
#else
    v_Layer = vec4(a_TexCoord, 0.0, 0.0);
    vec2 drift = vividBreeze(g_Speed * g_Time, g_Phase, 1.0);
    vec2 shift = drift * g_Strength * 100.0 * vividCornerWeight(a_TexCoord) * g_DirectionWeights;
    gl_Position = mul(vec4(a_Position.xy + shift, a_Position.z, 1.0), g_ModelViewProjectionMatrix);
#endif
}
