#include "common.h"
#include "fx/layer.h"
uniform float g_Time;
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform float g_Speed; // {"material":"speed","default":1}
uniform float g_PhaseOffset; // {"material":"phase","default":0}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0.5}
uniform float g_Rough; // {"material":"rough","default":0.2}
varying vec2 v_Gaze;

vec2 vividFixation(float frame) {
    return sin(frame * 2.5 + vec2(1.0, 2.0)) + sin(frame * 1.9);
}

void main() {
    gl_Position = vividLayerVertex();
    float clock = g_Speed * g_Time;
    clock += g_PhaseOffset;
    float phase = 0.5 - 0.5 * cos(M_PI * frac(clock));
    float frame = floor(clock);
    float weight = smoothstep(1.0 - g_Rough, 1.0, phase);
    vec2 goal = mix(vividFixation(frame), vividFixation(frame + 1.0), weight);
    vec2 drift = g_NoiseAmount * vec2(sin(clock), cos(clock));
    v_Gaze = (goal + drift) * (0.001 * g_Scale);
}
