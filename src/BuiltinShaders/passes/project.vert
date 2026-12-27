#include "vivid_skin.h"
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
varying vec3 v_Projected;

void main() {
    v_Uv = a_TexCoord;
    vec4 objectPos = vec4(a_Position, 1.0);
#if SKINNING
    vec3 deformed = CAST3(0.0);
    [unroll]
    for (int i = 0; i != 4; ++i) {
        deformed += mul(objectPos, g_Bones[a_BlendIndices[i]]) * a_BlendWeights[i];
    }
    objectPos.xyz = deformed;
#endif
    vec4 clip = mul(objectPos, g_ModelViewProjectionMatrix);
    v_Projected = clip.xyw;
#ifdef HLSL
    v_Projected.y *= -1.0;
#endif
#ifdef TRANSFORM
    gl_Position = clip;
#else
    gl_Position = objectPos;
#endif
}
