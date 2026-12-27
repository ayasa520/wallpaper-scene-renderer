// [COMBO] {"combo":"BLENDMODE","default":9}
// [COMBO] {"combo":"PULSEALPHA","default":0}
// [COMBO] {"combo":"PULSECOLOR","default":1}
#include "common.h"
#include "common_blending.h"
uniform float g_Time;
uniform float g_PulseSpeed; // {"material":"speed","default":3}
uniform float g_PulsePhase; // {"material":"phase","default":0}
uniform float g_PulseAmount; // {"material":"amount","default":1}
uniform vec2 g_PulseThresholds; // {"material":"bounds","default":"0 1"}
uniform float g_NoiseSpeed; // {"material":"noisespeed","default":0.5}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0}
uniform float g_Power; // {"material":"power","default":1}
uniform vec3 g_TintColor1; // {"material":"tintlow","type":"color","default":"1 1 1"}
uniform vec3 g_TintColor2; // {"material":"tinthigh","type":"color","default":"1 1 1"}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/noise"}
uniform sampler2D g_Texture2; // {"combo":"MASK","mode":"opacitymask"}
varying vec4 v_Layer;
#if AUDIOPROCESSING
varying float v_Response;
#endif

float vividPulse() {
#if AUDIOPROCESSING
    return v_Response;
#else
    float clockValue = g_Time * g_PulseSpeed + (g_PulsePhase - M_PI_HALF);
    float wave = sin(clockValue) * 0.5 + 0.5;
    float signal = smoothstep(g_PulseThresholds.x, g_PulseThresholds.y, wave) * g_PulseAmount;
    vec2 drift = g_Time * vec2(0.08333333, 0.02777777) * g_NoiseSpeed;
    return pow(signal + texSample2D(g_Texture1, drift).r * g_NoiseAmount, g_Power);
#endif
}

void main() {
    float response = vividPulse();
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    vec4 result = pixel;
#if PULSECOLOR
    result.rgb = ApplyBlending(BLENDMODE, pixel.rgb * g_TintColor1, pixel.rgb * g_TintColor2, response);
#endif
#if PULSEALPHA
    result.a *= response;
#endif
#if MASK
    result = mix(pixel, result, texSample2D(g_Texture2, v_Layer.zw).r);
#endif
    gl_FragColor = vec4(max(result.rgb, CAST3(0.0)), result.a);
}
