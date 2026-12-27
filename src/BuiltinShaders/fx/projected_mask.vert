#include "fx/quad.h"
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#endif
}
