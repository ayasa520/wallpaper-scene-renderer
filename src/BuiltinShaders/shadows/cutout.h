#include "shadows/clip.h"
#if NATIVEBLENDPREP == 2
uniform sampler2D g_Texture0; // {"material":"albedo"}
varying vec2 v_Uv;
#endif

void main() {
    vividShadowClip();
#if NATIVEBLENDPREP == 2
    vec4 tint = texSample2D(g_Texture0, v_Uv);
    tint.a = vividShadowCoverage(tint.a, fwidth(tint.a - VIVID_ALPHA_ORIGIN));
    gl_FragColor = tint;
#else
    gl_FragColor = CAST4(1.0);
#endif
}
