uniform sampler2D g_Texture0;
#include "vivid_resample.h"
varying vec2 v_Uv;
void main() {
    gl_FragColor = vividSampleColor(v_Uv);
}
