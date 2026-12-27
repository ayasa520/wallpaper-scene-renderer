#include "fx/depth.h"
uniform mat4 g_EffectTextureProjectionMatrixInverse;
uniform vec2 g_ParallaxPosition;
varying vec2 v_EyeUV;

void main() {
    gl_Position = vividDepthVertex();
    mat3 basis = CAST3X3(g_EffectTextureProjectionMatrixInverse);
    vec2 right = normalize(mul(vec3(1.0, 0.0, 0.0), basis).xy);
    vec2 up = normalize(mul(vec3(0.0, 1.0, 0.0), basis).xy);
    vec2 delta = g_ParallaxPosition * 2.0 - 1.0;
    v_EyeUV = (right * delta.x + up * delta.y) * 0.5 + 0.5;
}
