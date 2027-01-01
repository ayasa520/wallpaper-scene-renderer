#include "common_blending.h"
#include "vivid_coverage.h"
uniform vec4 g_Color4;
uniform sampler2D g_Texture0;
#include "vivid_resample.h"
uniform sampler2D g_Texture4;
varying vec2 v_Uv;
varying vec4 v_Clip;
#if SKINNING_ALPHA
varying float v_Opacity;
#endif

void main() {
    vec2 uv = (v_Clip.xy / v_Clip.w) * vec2(0.5, -0.5) + vec2(0.5, 0.5);
    vec4 dst = texSample2D(g_Texture4, uv);
    vec4 src = vividSampleColor(v_Uv) * g_Color4;
#if SKINNING_ALPHA
    src.a *= v_Opacity;
#endif
    vec3 rgb = ApplyBlending(BLENDMODE, dst.rgb, src.rgb, src.a);
    gl_FragColor = vec4(rgb, dst.a);
    vividImageCoverage(gl_FragColor.a);
}
