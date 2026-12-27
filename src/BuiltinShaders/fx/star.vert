// [COMBO] {"combo":"EDGES","default":4}
#include "common.h"
uniform float g_Time;
uniform float g_Direction; // {"material":"direction","default":0}
uniform float g_Speed; // {"material":"speed","default":0}
uniform vec4 g_Texture0Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
varying vec2 v_Directions[5];

void main() {
    v_Uv = a_TexCoord;
    gl_Position = vec4(a_Position, 1.0);
    vec2 base = rotateVec2(vec2(0.0, 0.5), g_Time * g_Speed);
    float aspect = g_Texture0Resolution.x / g_Texture0Resolution.y;
    for (int i = 0; i < 5; ++i) {
        vec2 direction = CAST2(0.0);
        if (i < EDGES) {
#if EDGES == 2 || EDGES == 4
            vec2 axis = i < 2 ? base : vec2(-base.y, base.x);
            direction = rotateVec2(axis, g_Direction);
            if ((i & 1) != 0) direction = -direction;
#elif EDGES == 3
            direction = rotateVec2(base, g_Direction + M_PI_2 * (float(i) * 0.3333));
#else
            direction = rotateVec2(base, g_Direction + M_PI_2 * (float(i) * 0.2));
#endif
        }
        v_Directions[i] = direction * vec2(1.0, aspect);
    }
}
