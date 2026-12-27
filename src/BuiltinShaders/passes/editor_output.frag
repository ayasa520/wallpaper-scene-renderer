#include "passes/color.h"
uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
    vec3 rgb = saturate(texSample2D(g_Texture0, v_Uv).rgb);
    gl_FragColor = vec4(vividDecodeSRGB(rgb), 1.0);
}
