// [COMBO] {"combo":"SHAPE","default":0,"material":"Position"}
// [COMBO] {"combo":"TRANSPARENCY","default":1,"material":"Transparency"}
// [COMBO] {"combo":"RESOLUTION","default":32,"material":"Frequency Resolution"}
// [COMBO] {"combo":"BLENDMODE","default":0,"material":"ui_editor_properties_blend_mode"}
// [COMBO] {"combo":"A_SMOOTH_CURVE","default":0,"material":"Smooth curve"}
// [COMBO] {"combo":"ANTIALIAS","default":0,"material":"Anti-aliasing"}
// [COMBO] {"combo":"CLIP_LOW","default":0,"material":"Hide Below Lower Bounds"}
// [COMBO] {"combo":"CLIP_HIGH","default":0,"material":"Hide Above Upper Bounds"}
#include "common.h"
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform float u_BarCount; // {"default":32,"material":"Bar Count"}
uniform vec2 u_BarBounds; // {"default":"0 1","material":"Lower/Upper Bar Bounds"}
uniform vec2 u_CircleAngles; // {"default":"0 360","material":"Circle Start/End Angles"}
uniform vec3 u_BarColor; // {"default":"1 1 1","type":"color","material":"Bar Color"}
uniform float u_BarOpacity; // {"default":1,"material":"ui_editor_properties_opacity"}
uniform float u_BarSpacing; // {"default":0.1,"material":"Bar Spacing"}
uniform vec2 u_AASmoothness; // {"default":"0.02 0.02","material":"Anti-alias blurring"}
varying vec2 v_Uv;

#if RESOLUTION == 16
uniform float g_AudioSpectrum16Left[16];
uniform float g_AudioSpectrum16Right[16];
vec2 vividBin(int i) { return vec2(g_AudioSpectrum16Left[i], g_AudioSpectrum16Right[i]); }
#elif RESOLUTION == 64
uniform float g_AudioSpectrum64Left[64];
uniform float g_AudioSpectrum64Right[64];
vec2 vividBin(int i) { return vec2(g_AudioSpectrum64Left[i], g_AudioSpectrum64Right[i]); }
#else
uniform float g_AudioSpectrum32Left[32];
uniform float g_AudioSpectrum32Right[32];
vec2 vividBin(int i) { return vec2(g_AudioSpectrum32Left[i], g_AudioSpectrum32Right[i]); }
#endif

float vividWrap(float x, float period) {
    return x - floor(x / period) * period;
}

vec2 vividBarCoordinates(vec2 uv) {
#if SHAPE == 4 || SHAPE == 5
    vec2 p = (uv - 0.5) * 2.0;
    vec2 limits = u_CircleAngles * (1.0 / 360.0);
    float arc = limits.y - limits.x;
    float angle = (atan2(p.y, p.x) + M_PI) / M_PI_2;
    float span = abs(vividWrap(arc - 1.0, 4.0) - 2.0) - 1.0;
    float frequency = frac(angle - min(limits.x, limits.y)) / span;
    uv = vec2(frequency + float(arc < 0.0), length(p));
#elif SHAPE == 2 || SHAPE == 3 || SHAPE == 6 || SHAPE == 8
    uv = uv.yx;
#endif
#if SHAPE == 1 || SHAPE == 2 || SHAPE == 4
    uv.y = 1.0 - uv.y;
#elif SHAPE == 6 || SHAPE == 7
    uv.y = frac(0.5 - uv.y);
#endif
    return uv;
}

float vividBarFill(float y, float volume, float capY) {
#if SHAPE >= 6
    float height = 0.5;
#else
    float height = 1.0;
#endif
    float top = height * mix(u_BarBounds.x, u_BarBounds.y, volume);
#if ANTIALIAS
    float radius = u_AASmoothness.y * 0.05 * saturate(volume * 100.0);
    float mask = smoothstep(y - radius, y + radius, top);
#if CLIP_LOW
    mask *= 1.0 - smoothstep(y - radius, y + radius, u_BarBounds.x * height);
#endif
#if CLIP_HIGH
    mask *= smoothstep(y - radius, capY + radius, u_BarBounds.y);
#endif
#else
    float mask = step(y, top);
#if CLIP_LOW
    mask *= 1.0 - step(y, u_BarBounds.x * height);
#endif
#if CLIP_HIGH
    mask *= step(y, u_BarBounds.y);
#endif
#endif
    return mask;
}

float vividBand(vec2 uv) {
    float x = uv.x * u_BarCount;
#if A_SMOOTH_CURVE
    float sampleAt = uv.x * float(RESOLUTION);
#else
    float sampleAt = floor(x) / u_BarCount * float(RESOLUTION);
#endif
    float i = vividWrap(sampleAt, float(RESOLUTION));
    vec2 lo = vividBin(int(i));
    vec2 hi = vividBin(int(vividWrap(i + 1.0, float(RESOLUTION))));
    float fade = smoothstep(0.0, 1.0, frac(sampleAt));
    float y = 1.0 - uv.y;
#if SHAPE >= 6
    vec2 level = mix(lo, hi, fade);
    float left = vividBarFill(uv.y, level.x, y);
    float right = vividBarFill(y, level.y, y);
#if SHAPE == 6 || SHAPE == 7
    left *= float(uv.y < 0.49);
    right *= float(uv.y > 0.51);
#endif
    float bars = max(left, right);
#else
    float mono = mix((lo.x + lo.y) * 0.5, (hi.x + hi.y) * 0.5, fade);
    float bars = vividBarFill(y, mono, y);
#endif
#if SHAPE == 4 || SHAPE == 5
    float dir = sign(u_CircleAngles.y - u_CircleAngles.x);
    bars *= float(uv.x > 0.0 && uv.x * dir < 1.0);
#endif
#if !A_SMOOTH_CURVE
    float gap = abs(frac(x) * 2.0 - 1.0);
#if ANTIALIAS
    float edge = smoothstep(gap - u_AASmoothness.x, gap + u_AASmoothness.x, 1.0 - u_BarSpacing);
    bars *= max(1.0 - step(0.01, u_BarSpacing), edge);
#else
    bars *= step(gap, 1.0 - u_BarSpacing);
#endif
#endif
    return bars;
}

void main() {
    vec4 scene = texSample2D(g_Texture0, v_Uv);
    float amplitude = vividBand(vividBarCoordinates(v_Uv));
    float strength = amplitude * u_BarOpacity;
    vec3 under = mix(u_BarColor, scene.rgb, scene.a);
    vec3 color = ApplyBlending(BLENDMODE, under, u_BarColor, strength);
#if TRANSPARENCY == 1
    float alpha = strength;
#elif TRANSPARENCY == 2
    float alpha = max(scene.a, strength);
#elif TRANSPARENCY == 3
    float alpha = max(0.0, scene.a - strength);
#elif TRANSPARENCY == 4
    float alpha = scene.a * amplitude * u_BarOpacity;
#elif TRANSPARENCY == 5
    float alpha = u_BarOpacity;
#else
    float alpha = scene.a;
#endif
    gl_FragColor = vec4(color, alpha);
}
