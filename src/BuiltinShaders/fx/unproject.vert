#include "fx/quad.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

void main() {
    v_Uv = a_TexCoord;
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#endif
}
