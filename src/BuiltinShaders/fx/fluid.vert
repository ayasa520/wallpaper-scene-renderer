#include "fx/quad.h"
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif
#if LIGHTING
uniform mat4 g_EffectModelMatrix;
varying vec3 v_Surface;
#endif

void main() {
    vec4 local = vec4(a_Position, 1.0);
    v_Uv = a_TexCoord;
    gl_Position = mul(local, g_ModelViewProjectionMatrix);
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#endif
#if LIGHTING
    vec3 position = mul(local, g_EffectModelMatrix).xyz;
    v_Surface = position;
#endif
}
