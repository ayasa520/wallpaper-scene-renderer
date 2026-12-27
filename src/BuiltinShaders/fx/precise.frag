// [COMBO] {"combo":"BLURALPHA","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2; // {"combo":"MASK","mode":"opacitymask"}
#include "common_blur.h"
varying vec4 v_Filter;
#if MASK
varying vec2 v_Mask;
#endif

void main() {
    vec2 uv = v_Filter.xy;
#if KERNEL == 2
    vec4 result = blur3a(uv, v_Filter.zw);
#elif KERNEL == 1
    vec4 result = blur7a(uv, v_Filter.zw);
#else
    vec4 result = blur13a(uv, v_Filter.zw);
#endif
#if MASK || !BLURALPHA
    vec4 source = texSample2D(g_Texture1, uv);
#if MASK
    result = mix(source, result, texSample2D(g_Texture2, v_Mask).r);
#endif
#if !BLURALPHA
    result.a = source.a;
#endif
#endif
    gl_FragColor = result;
}
