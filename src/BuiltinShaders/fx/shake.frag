// [COMBO] {"combo":"NOISE","default":0}
// [COMBO] {"combo":"DIRECTION","default":0}
#include "fx/jitter.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"flowmask","default":"util/noflow"}
uniform sampler2D g_Texture2; // {"combo":"TIMEOFFSET","mode":"opacitymask","default":"util/black"}
uniform sampler2D g_Texture3; // {"combo":"MASK","mode":"opacitymask"}
uniform float g_Speed; // {"material":"speed","default":1}
uniform float g_Amp; // {"material":"strength","default":0.1}
uniform vec2 g_Friction; // {"material":"friction","default":"1 1"}
uniform float g_Time;
varying vec4 v_Layer;
varying vec2 v_Range;
#if MASK
varying vec4 v_Mask;
#endif
#if AUDIOPROCESSING
varying float v_Response;
#endif

float vividDisplacement() {
#if AUDIOPROCESSING
#if DIRECTION == 1
    return 1.0 - v_Response;
#elif DIRECTION == 2
    return -v_Response;
#else
    return v_Response;
#endif
#else
    float phase = 0.0;
#if TIMEOFFSET
    phase = texSample2D(g_Texture2, v_Layer.zw).r * M_PI_2;
#endif
#if NOISE
    float amount = vividJitter(g_Speed * g_Time, phase, g_Friction);
#else
    float angle = g_Speed * g_Time + phase;
    float ramp = sin(frac(angle / M_PI_2) * M_PI_2) * 0.498 + 0.5;
    float amount = mix(1.0 - pow(1.0 - ramp, g_Friction.x),
                       pow(ramp, g_Friction.y), step(0.0, cos(angle)));
#endif
    float strength = saturate((amount - v_Range.x) * v_Range.y);
#if DIRECTION == 0
    return strength * 2.0 - 1.0;
#elif DIRECTION == 2
    return strength - 1.0;
#else
    return strength;
#endif
#endif
}

void main() {
    vec2 field = (texSample2D(g_Texture1, v_Layer.zw).rg - 0.498) * 2.0;
    vec2 shift = vividDisplacement() * g_Amp * g_Amp * field;
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy + shift);
#if MASK
    float coverage = texSample2D(g_Texture3, v_Mask.xy + shift * v_Mask.zw).r;
    pixel = mix(texSample2D(g_Texture0, v_Layer.xy), pixel, coverage);
#endif
    gl_FragColor = pixel;
}
