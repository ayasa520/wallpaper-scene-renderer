// [COMBO] {"combo":"SSAOQUALITY","default":2}
uniform sampler2D g_Texture0;
uniform vec4 g_Texture0Resolution;
varying vec2 v_Uv;
#if SSAOBLUR
#include "passes/visibility_blur.h"
#else
#include "passes/visibility_slices.h"
#endif

void main() {
    vec2 visibility = vividVisibility(v_Uv, 1.0 / g_Texture0Resolution.xy);
    gl_FragColor = vec4(visibility, 0.0, 1.0);
}
