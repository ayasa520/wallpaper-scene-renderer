// [COMBO] {"combo":"TINTMASKALPHA"}
#include "shadows/clip.h"
#if NATIVEBLENDPREP == 2
uniform sampler2D g_Texture0; // {"material":"albedo"}
uniform float g_TintAlpha; // {"default":1,"material":"alpha"}
varying vec2 v_Uv;
#if VERTEXCOLOR
varying float v_Opacity;
#endif
#endif

void main() {
    vividShadowClip();
    float a = 1.0;
#if NATIVEBLENDPREP == 2
#if !TINTMASKALPHA
    a = texSample2D(g_Texture0, v_Uv).a;
#if VERTEXCOLOR
    a *= v_Opacity;
#endif
#endif
    a *= g_TintAlpha;
    a = saturate(vividShadowCoverage(a, fwidth(a)));
#endif
    gl_FragColor = vec4(1.0, 1.0, 1.0, a);
}
