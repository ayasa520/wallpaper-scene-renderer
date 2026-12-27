#include "common.h"
#include "fx/quad.h"
#include "fx/layer.h"
uniform float g_Direction; // {"material":"direction","default":0}
uniform float g_ReflectionOffset; // {"material":"offset","default":0}
varying vec3 v_Mirror;

void main() {
    gl_Position = vividLayerVertex();
#if PERSPECTIVE
    v_Mirror = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#else
    vec2 relative = a_TexCoord - 0.5;
    relative.y = -(relative.y + g_ReflectionOffset);
    v_Mirror = vec3(rotateVec2(relative, g_Direction) + 0.5, 1.0);
#endif
}
