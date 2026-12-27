#include "fx/depth.h"
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform float g_Strength; // {"material":"strength","default":0.1}
varying vec3 v_NormalMap;

void main() {
    gl_Position = vividDepthVertex();
    v_NormalMap = vec3(g_Scale * a_TexCoord, g_Strength * abs(g_Strength));
}
