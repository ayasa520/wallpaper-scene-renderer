#include "fx/quad.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec4 g_Texture0Resolution;
uniform mat4 g_EffectTextureProjectionMatrixInverse;
uniform vec2 g_PointerPosition;
uniform vec2 g_PointerPositionLast;
uniform float g_RippleScale; // {"material":"ripplescale","default":1}
varying vec2 v_Uv;
varying vec4 v_Path;
varying vec3 v_Brush;

vec2 vividPointerUV(vec2 mouse) {
    vec2 xy = vec2(mouse.x, 1.0 - mouse.y) * 2.0 - 1.0;
    vec4 layer = mul(vec4(xy, 0.0, 1.0), g_EffectTextureProjectionMatrixInverse);
    vec2 uv = (layer.xy * 0.5) / layer.w + 0.5;
    uv.y = 1.0 - uv.y;
#if PERSPECTIVE == 1
    vec3 projected = mul(vec3(uv, 1.0), inverse(vividQuad()));
    uv = projected.xy / projected.z;
#endif
    return uv;
}

void main() {
    v_Uv = a_TexCoord;
    gl_Position = vec4(a_Position, 1.0);
    v_Path = vec4(vividPointerUV(g_PointerPositionLast), vividPointerUV(g_PointerPosition));
    float radius = 60.0 / max(g_RippleScale, 0.0001);
    float aspect = g_Texture0Resolution.y / g_Texture0Resolution.x;
    v_Brush = vec3(radius, aspect * radius, 100.0 * length(g_PointerPosition - g_PointerPositionLast));
}
