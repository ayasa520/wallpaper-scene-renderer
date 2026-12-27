uniform sampler2D g_Texture0;
#include "common_blur.h"
varying vec4 v_Filter;

void main() {
#if KERNEL == 2
    gl_FragColor = blur3a(v_Filter.xy, v_Filter.zw);
#elif KERNEL == 1
    gl_FragColor = blur7a(v_Filter.xy, v_Filter.zw);
#else
    gl_FragColor = blur13a(v_Filter.xy, v_Filter.zw);
#endif
}
