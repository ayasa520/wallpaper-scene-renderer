#include "fx/quad.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

void main() {
    v_Uv = a_TexCoord;
    gl_Position = vec4(a_Position, 1.0);
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), vividQuad());
#endif
}
