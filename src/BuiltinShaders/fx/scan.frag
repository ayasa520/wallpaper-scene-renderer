// [COMBO] {"combo":"BLENDMODE","default":32}
#include "common_blending.h"
uniform float g_Time;
uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1; // {"mode":"depth","default":"util/black"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform float u_speed; // {"material":"speed","default":0.3}
uniform float u_depthScale; // {"material":"granularity","default":1}
uniform float u_width; // {"material":"width","default":0.15}
uniform float u_delay; // {"material":"delay","default":2}
uniform float u_amount; // {"material":"brightness","default":1}
uniform vec3 u_color; // {"material":"color","default":"1 1 1","type":"color"}
uniform float u_depthStart; // {"material":"depthstart","default":1}
uniform float u_depthEnd; // {"material":"depthend","default":0.15}
uniform float u_fadeSides; // {"material":"fadesides","default":0}
uniform float u_fadeTop; // {"material":"fadetop","default":0}
uniform float u_fadeBottom; // {"material":"fadebottom","default":0}
varying vec4 v_Layer;
#if MASK
varying vec2 v_Mask;
#endif

float vividMargin(float distanceUV, float width) {
    return smoothstep(0.0, max(width, 0.0001), distanceUV);
}

void main() {
    float lengthZ = u_depthEnd - u_depthStart;
    float z = texSample2D(g_Texture1, v_Layer.zw).r - u_depthStart;
    z /= abs(lengthZ) < 0.0001 ? 0.0001 : lengthZ;
    float period = max(1.0, u_delay);
    float elapsed = frac(g_Time * u_speed) * period;
    float t = frac((z * u_depthScale - elapsed) / period) * period;
    float band = 1.0 - vividMargin(min(t, period - t), u_width);
    float inside = smoothstep(0.0, 0.1, z) * smoothstep(1.0, 0.9, z);
    float windowUV = vividMargin(min(v_Layer.x, 1.0 - v_Layer.x), u_fadeSides);
    windowUV *= vividMargin(v_Layer.y, u_fadeTop);
    windowUV *= vividMargin(1.0 - v_Layer.y, u_fadeBottom);
    float amount = band * inside * windowUV;
#if MASK
    amount *= texSample2D(g_Texture2, v_Mask).r;
#endif
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    vec3 lit = ApplyBlending(BLENDMODE, pixel.rgb, u_color, 1.0);
    gl_FragColor = vec4(mix(pixel.rgb, lit, saturate(amount * u_amount)), pixel.a);
}
