// [COMBO] {"combo":"MODE","default":0}
#include "common.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform float g_Direction; // {"material":"angle","default":0,"conversion":"rad2deg"}
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform vec2 g_Offset; // {"material":"offset","default":"0 0"}
varying vec2 v_Uv;

vec2 vividTransform(vec2 uv) {
    vec2 centered = rotateVec2(uv - 0.5, -g_Direction);
    return g_Scale * (centered + g_Offset) + 0.5;
}

void main() {
    vec3 p = a_Position;
    v_Uv = a_TexCoord;
#if MODE == 0
    v_Uv = vividTransform(a_TexCoord);
#elif MODE == 1
    p.xy = vividTransform(a_Position.xy);
#endif
    gl_Position = mul(vec4(p, 1.0), g_ModelViewProjectionMatrix);
}
