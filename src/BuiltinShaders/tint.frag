#include "vivid_coverage.h"
uniform vec4 g_Color4;
uniform sampler2D g_Texture0;
#include "vivid_resample.h"
varying vec2 v_Uv;
#if SKINNING_ALPHA
varying float v_Opacity;
#endif
#if CLIPPINGTARGET
#include "common_fragment.h"
varying vec3 v_Projected;
uniform sampler2D g_Texture8;
#endif
void main() {
    gl_FragColor = vividSampleColor(v_Uv) * g_Color4;
#if SKINNING_ALPHA
    gl_FragColor.a *= v_Opacity;
#endif
#if CLIPPINGTARGET
    vec2 maskUV = ClipSpaceToScreenSpace(v_Projected);
    gl_FragColor.a *= texSample2D(g_Texture8, maskUV).r;
#endif
    vividImageCoverage(gl_FragColor.a);
}
