// [COMBO] {"combo":"BLENDMODE","default":30}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform float g_BlendAlpha; // {"material":"alpha","default":1}
uniform vec3 g_TintColor; // {"material":"color","type":"color","default":"1 0 0"}
varying vec4 v_Layer;

void main() {
    float amount = g_BlendAlpha;
#if MASK
    float mask = texSample2D(g_Texture1, v_Layer.zw).r;
    amount *= mask;
#endif
    vec4 source = texSample2D(g_Texture0, v_Layer.xy);
#if BLENDMODE == 0
    source.a = 1.0;
#endif
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, source.rgb, g_TintColor, amount), source.a);
}
