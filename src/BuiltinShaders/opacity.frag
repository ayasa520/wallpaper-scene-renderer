uniform float g_Alpha;
uniform sampler2D g_Texture0;
#include "vivid_resample.h"
varying vec2 v_Uv;
void main() {
    vec4 sampled = vividSampleColor(v_Uv);
    gl_FragColor = vec4(sampled.rgb, sampled.a * g_Alpha);
}
