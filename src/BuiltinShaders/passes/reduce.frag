#include "passes/box.h"
#if OPACITYMASK
uniform sampler2D g_Texture1;
#endif

void main() {
    vec4 color = vividBoxMean();
#if !WRITEALPHA
    color.a = 1.0;
#elif OPACITYMASK
    color.a *= texSample2D(g_Texture1, v_Uv).r;
#endif
    gl_FragColor = color;
}
