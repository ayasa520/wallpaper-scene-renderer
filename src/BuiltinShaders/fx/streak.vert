#include "fx/layer.h"
#if OFFSET
uniform vec4 g_Texture2Resolution;
varying vec2 v_Timing;
#endif
void main() {
    gl_Position = vividLayerVertex();
#if OFFSET
    v_Timing = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
}
