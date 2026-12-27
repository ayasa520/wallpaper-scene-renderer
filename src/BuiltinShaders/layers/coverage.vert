#include "models/puppet.h"
uniform mat4 g_ModelViewProjectionMatrix;
varying vec2 v_Uv;
#if SKINNING_ALPHA || MORPHING
varying float v_Opacity;
#endif

void main() {
    float alpha;
    vec3 p = vividPuppetPose(vividPuppetOrigin(), alpha);
    gl_Position = mul(vec4(p, 1.0), g_ModelViewProjectionMatrix);
    v_Uv = vividPuppetUv(a_TexCoord);
#if SKINNING_ALPHA || MORPHING
    v_Opacity = alpha;
#endif
}
