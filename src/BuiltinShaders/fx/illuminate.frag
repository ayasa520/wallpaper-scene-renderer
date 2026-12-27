// [COMBO] {"combo":"BLENDMODE","default":9}
// [COMBO] {"combo":"COPYBG","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;
#if COPYBG
uniform sampler2D g_Texture2; // {"default":"_rt_FullFrameBuffer"}
varying vec3 v_Background;
#endif

void main() {
    vec4 glow = texSample2D(g_Texture0, v_Uv);
#if BLENDMODE == 0
    gl_FragColor = glow;
#else
    vec4 pixel = texSample2D(g_Texture1, v_Uv);
#if COPYBG
    vec2 uv = v_Background.xy / v_Background.z * 0.5 + 0.5;
    pixel.rgb = mix(texSample2D(g_Texture2, uv).rgb, pixel.rgb, pixel.a);
#endif
    vec3 lit = ApplyBlending(BLENDMODE, pixel.rgb, glow.rgb, glow.a);
    float alpha = pixel.a + glow.a;
    alpha = saturate(alpha);
    gl_FragColor = vec4(lit, alpha);
#endif
}
