#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;
varying vec3 v_Projected;

void main() {
    vec4 color = texSample2D(g_Texture0, v_Uv);
#if BLENDMODE
    vec2 at = 0.5 * (v_Projected.xy / v_Projected.z) + 0.5;
    vec4 target = texSample2D(g_Texture1, at);
    color = vec4(ApplyBlending(BLENDMODE, target.rgb, color.rgb, color.a), target.a);
#endif
    gl_FragColor = color;
}
