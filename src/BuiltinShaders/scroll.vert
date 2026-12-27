#include "vivid_layer.h"
uniform float g_Time;
uniform float g_ScrollX; // {"material":"Scroll 1 X","default":0}
uniform float g_ScrollY; // {"material":"Scroll 1 Y","default":0}
#if MULTI
uniform float g_Scroll2X; // {"material":"Scroll 2 X","default":0}
uniform float g_Scroll2Y; // {"material":"Scroll 2 Y","default":0}
varying vec2 v_Overlay;
#endif

vec2 advanceUV(vec2 speed) {
    return a_TexCoord + (speed * abs(speed)) * g_Time;
}

void main() {
    gl_Position = vividLayerVertex();
#if !SPRITESHEET
    v_Uv = advanceUV(vec2(g_ScrollX, g_ScrollY));
#endif
#if MULTI
    v_Overlay = advanceUV(vec2(g_Scroll2X, g_Scroll2Y));
#endif
}
