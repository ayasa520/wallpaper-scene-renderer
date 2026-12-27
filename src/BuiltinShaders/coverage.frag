#include "vivid_coverage.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform vec4 g_RenderVar0;
varying vec2 v_Uv;
#if SKINNING_ALPHA || MORPHING
varying float v_Opacity;
#endif

void main() {
    float mask = texSample2D(g_Texture1, v_Uv).r;
    float alpha = texSample2D(g_Texture0, v_Uv).a;
    float coverage = mix(pow(alpha, 4.0), alpha, mask);
#if NATIVEBLENDPREP == 2
    coverage = saturate(coverage + 0.05);
#endif
#if SKINNING_ALPHA || MORPHING
    coverage *= v_Opacity;
#endif
    float value = mask * coverage;
    gl_FragColor = vec4(mix(value, 1.0 - value, g_RenderVar0.x), 0.0, 0.0, coverage);
#if NATIVEBLENDPREP == 2
    gl_FragColor.a = vividCoverage(coverage);
#endif
}
