// [COMBO] {"combo":"BLENDMODE","default":12}
// [COMBO] {"combo":"GREYSCALE","default":1}
#include "common.h"
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/noise"}
uniform sampler2D g_Texture2; // {"combo":"MASK","mode":"opacitymask"}
uniform float g_NoiseAlpha; // {"material":"strength","default":2}
uniform float g_NoisePower; // {"material":"exponent","default":0.5}
varying vec4 v_Layer;
varying vec4 v_Grain;


vec3 vividGrain(vec3 rgb) {
#if GREYSCALE
    return CAST3(greyscale(rgb));
#else
    return rgb;
#endif
}

void main() {
    vec3 first = vividGrain(texSample2D(g_Texture1, v_Grain.xy).rgb);
    vec3 second = vividGrain(texSample2D(g_Texture1, v_Grain.zw).gbr);
    vec3 grain = pow(saturate(first * second), CAST3(g_NoisePower));
    float amount = g_NoiseAlpha;
#if MASK
    amount *= texSample2D(g_Texture2, v_Layer.zw).r;
#endif
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, pixel.rgb, grain, amount), pixel.a);
}
