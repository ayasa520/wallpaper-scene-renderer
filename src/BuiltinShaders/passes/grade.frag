#include "common.h"
uniform sampler2D g_Texture0;
uniform vec4 g_Params; // {"material":"params","default":"1 1 1 0"}
#if LUT
uniform sampler3D g_Texture1;
uniform float g_LutParams; // {"material":"lutparams","default":1}
#endif
varying vec2 v_Uv;

void main() {
    vec4 sampleColor = texSample2D(g_Texture0, v_Uv);
    vec3 rgb = sampleColor.rgb;
#if COL
    vec3 tone = rgb2hsv(mix(CAST3(0.5), rgb, g_Params.y));
    tone += vec3(g_Params.w, 0.0, 0.0);
    tone.yz *= g_Params.zx;
    rgb = hsv2rgb(tone);
#endif
#if LUT
    vec3 graded = texSample3D(g_Texture1, rgb).rgb;
#if HDR
    graded *= 1.0 + dot(max(rgb - 1.0, 0.0), CAST3(1.0));
#endif
    rgb = mix(rgb, graded, g_LutParams);
#endif
    gl_FragColor = vec4(rgb, sampleColor.a);
}
