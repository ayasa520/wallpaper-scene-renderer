#include "passes/color.h"
uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Uv);
    gl_FragColor = vec4(vividDecodeSRGB(pixel.rgb), pixel.a);
}
