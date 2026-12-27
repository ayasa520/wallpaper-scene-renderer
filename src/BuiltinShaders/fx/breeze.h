#include "common.h"
uniform float g_Time;
uniform float g_Power; // {"material":"power","default":1}

float vividHarmonics(vec4 angles, float gain) {
    vec4 signal = sin(angles);
    vec4 curve = sign(signal) * pow(abs(signal), CAST4(g_Power));
    return dot(curve, CAST4(gain));
}

// The same pair of oscillators drives both the card and the UV displacement.
vec2 vividBreeze(float t, float start, float gain) {
    const vec4 horizontal = vec4(1.0, -0.16161616, 0.0083333, -0.00019841);
    const vec4 vertical = vec4(-0.5, 0.041666666, -0.0013888889, 0.000024801587);
    return vec2(vividHarmonics(start + t * horizontal, gain),
                vividHarmonics((0.4 + start) + t * vertical, gain));
}
