// [COMBO] {"combo":"KERNEL","default":0}
// [COMBO] {"combo":"BLURALPHA","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform vec2 u_Center; // {"material":"center","default":"0.5 0.5"}
uniform float u_Scale; // {"material":"scale","default":1}
#include "common_blur.h"
varying vec4 v_Layer;

void main() {
    vec2 uv = v_Layer.xy;
#if KERNEL == 2
    vec4 result = blurRadial3a(uv, u_Center, u_Scale);
#elif KERNEL == 1
    vec4 result = blurRadial7a(uv, u_Center, u_Scale);
#else
    vec4 result = blurRadial13a(uv, u_Center, u_Scale);
#endif
#if MASK || !BLURALPHA
    vec4 source = texSample2D(g_Texture0, uv);
#if MASK
    result = mix(source, result, texSample2D(g_Texture1, v_Layer.zw).r);
#endif
#if !BLURALPHA
    result.a = source.a;
#endif
#endif
    gl_FragColor = result;
}
