// [COMBO] {"combo":"BLENDMODE","default":12}
// [COMBO] {"combo":"GREYSCALE","default":0}
// [COMBO] {"combo":"INVERTARTIFACTS","default":1}
#include "common.h"
#include "common_blending.h"
#include "fx/tape.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/noise"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform float g_DistortionStrength; // {"material":"distortionstrength","default":1}
uniform float g_DistortionSpeed; // {"material":"distortionspeed","default":1}
uniform float g_DistortionWidth; // {"material":"distortionwidth","default":1}
uniform float g_Tracking; // {"material":"tracking","default":0.5}

float vividHeadWarp(float row) {
    float carrier = sin(g_Time);
    float pulse = sign(carrier) * pow(abs(max(0.00001, carrier)), 4.0);
    float gap = abs(frac(g_Time * g_DistortionSpeed) - row);
    float band = smoothstep(0.01 * g_DistortionWidth, 0.0, gap);
    return pulse * g_DistortionStrength * 0.02 * band * g_NoiseAlpha;
}

float vividTapeGain(float setting) {
    return pow(max(0.0001, setting), 0.2);
}

vec3 vividTapeGrain(vec3 image, float dropout, float strength) {
    vec3 nearColor = texSample2D(g_Texture1, v_Grain.xy).rgb;
    vec3 farColor = texSample2D(g_Texture1, v_Grain.zw).gbr;
#if GREYSCALE
    nearColor = CAST3(greyscale(nearColor));
    farColor = CAST3(greyscale(farColor));
#endif
    vec3 grain = saturate(nearColor * farColor);
    vec3 tinted = ApplyBlending(BLENDMODE, image, grain, strength);
    vec3 raised = BlendOpacity(tinted, smoothstep(0.7, 1.0, grain), BlendLinearDodge, strength);
#if INVERTARTIFACTS
    return mix(raised, 1.0 - raised, dropout);
#else
    return raised + dropout;
#endif
}

void main() {
    vec2 a = texSample2D(g_Texture1, v_Lines.xy).rg;
    vec2 b = texSample2D(g_Texture1, v_Lines.zw).rg;
    float threshold = vividTapeGain(g_ArtifactsScale);
    float faults = step(0.001, g_NoiseScale) * step(0.9, a.x * threshold) * step(0.9, b.x * threshold);
    float dropout = faults * a.y * b.y;
    float leak = a.x * b.x * vividTapeGain(g_Chromatic) * a.y * b.y;
    float stripe = texSample2D(g_Texture1, vec2(g_Time, v_Lines.w)).r;
    float track = step(0.9, stripe) * 0.005 * g_Tracking;
    float shift = g_NoiseAlpha * leak * g_Chromatic * 0.1 + track;
    float amount = 1.0;
#if MASK
    amount = texSample2D(g_Texture2, v_Layer.zw).r;
#endif
    vec2 bend = vec2(vividHeadWarp(v_Layer.y), 0.0);
    vec2 uv = v_Layer.xy + vec2(shift * amount, 0.0);
    vec4 base = texSample2D(g_Texture0, uv + bend * amount);
    vec4 channels = v_Chroma;
    channels.xz += track;
    vec3 signal = vec3(base.r, texSample2D(g_Texture0, channels.xy + bend).g,
                       texSample2D(g_Texture0, channels.zw + bend).b);
    vec3 noisy = vividTapeGrain(signal, dropout, 0.1);
    gl_FragColor = mix(base, vec4(noisy, base.a), g_NoiseAlpha * amount);
}
