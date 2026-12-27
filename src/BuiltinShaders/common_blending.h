#ifndef VIVID_BLENDING_INCLUDED
#define VIVID_BLENDING_INCLUDED

vec4 Desaturate(vec3 color, float amount) {
    float neutral = dot(color, vec3(0.30, 0.59, 0.11));
    return vec4(mix(color, vec3(neutral, neutral, neutral), amount), 1.0);
}

vec3 ContrastSaturationBrightness(vec3 inputColor, float exposure, float chroma, float contrast) {
    vec3 lit = inputColor * exposure;
    float y = dot(lit, vec3(0.2125, 0.7154, 0.0721));
    vec3 adjusted = mix(vec3(y, y, y), lit, chroma);
    return mix(vec3(0.5, 0.5, 0.5), adjusted, contrast);
}

// Hue uses turns. Normalize the channel distances before subtracting them
// so nearly neutral inputs retain the same precision as saturated colors.
vec3 RGBToHSL(vec3 rgb) {
#ifdef HDR
    rgb = saturate(rgb);
#endif
    float hi = max(rgb.r, max(rgb.g, rgb.b));
    float lo = min(rgb.r, min(rgb.g, rgb.b));
    float width = hi - lo;
    float level = (lo + hi) * 0.5;
    if (width == 0.0) return vec3(0.0, 0.0, level);
    float span = level < 0.5 ? lo + hi : (2.0 - hi) - lo;
    vec3 phase = ((hi - rgb) / 6.0 + 0.5 * width) / width;
    float turn = phase.b - phase.g;
    if (hi != rgb.r) {
        turn = hi == rgb.g ? (1.0/3.0 + phase.r) - phase.b
                           : (2.0/3.0 + phase.g) - phase.r;
    }
    if (turn < 0.0) turn += 1.0;
    if (turn > 1.0) turn -= 1.0;
    return vec3(turn, width / span, level);
}
float HueToRGB(float low, float high, float phase) {
    float t = phase;
    if (t < 0.0) t += 1.0;
    if (t > 1.0) t -= 1.0;
    float range = high - low;
    if (t * 6.0 < 1.0) return low + (range * 6.0) * t;
    if (t < 0.5) return high;
    if (t * 3.0 >= 2.0) return low;
    return low + (range * (2.0/3.0 - t)) * 6.0;
}
vec3 HSLToRGB(vec3 components) {
    float s = components.y;
    float l = components.z;
    if (s == 0.0) return vec3(l, l, l);
    float high = l < 0.5 ? (1.0 + s) * l : (s + l) - l * s;
    float low = (l + l) - high;
    return vec3(HueToRGB(low, high, components.x + 1.0/3.0),
                HueToRGB(low, high, components.x),
                HueToRGB(low, high, components.x - 1.0/3.0));
}

float BlendColorBurnf(float d, float s) {
    if (s == 0.0) return 0.0;
    return max(0.0, 1.0 - (1.0 - d) / s);
}
float BlendColorDodgef(float d, float s) {
    if (s == 1.0) return 1.0;
    return min(1.0, d / (1.0 - s));
}
float BlendOverlayf(float d, float s) {
    if (d < 0.5) return (d + d) * s;
    return 1.0 - 2.0 * (1.0 - d) * (1.0 - s);
}
float BlendSoftLightf(float d, float s) {
    float gain = s + s;
    if (gain < 1.0) return (2.0 * d) * s + d * d * (1.0 - gain);
    return sqrt(d) * (gain - 1.0) + (2.0 * d) * (1.0 - s);
}

float BlendVividLightf(float d, float s) {
    if (s < 0.5) return BlendColorBurnf(d, s + s);
    return BlendColorDodgef(d, (s - 0.5) * 2.0);
}
float BlendPinLightf(float d, float s) {
    if (s < 0.5) return min(d, s + s);
    return max(d, (s - 0.5) * 2.0);
}
float BlendLinearLightf(float d, float s) {
    if (s < 0.5) return max(0.0, d + (s + s) - 1.0);
    return d + (s - 0.5) * 2.0;
}
float BlendHardMixf(float d, float s) { return step(0.5, BlendVividLightf(d, s)); }
float BlendReflectf(float d, float s) { return BlendColorDodgef(d * d, s); }

// Single-channel operations with branches must be evaluated independently
// for each color component. Expose both call styles to project effects.
#define VIVID_CHANNELS(name, fn) vec3 name(vec3 d, vec3 s) { return vec3(fn(d.x,s.x), fn(d.y,s.y), fn(d.z,s.z)); }
VIVID_CHANNELS(BlendSoftLight, BlendSoftLightf)
VIVID_CHANNELS(BlendOverlay, BlendOverlayf)
VIVID_CHANNELS(BlendColorDodge, BlendColorDodgef)
VIVID_CHANNELS(BlendColorBurn, BlendColorBurnf)
VIVID_CHANNELS(BlendVividLight, BlendVividLightf)
VIVID_CHANNELS(BlendLinearLight, BlendLinearLightf)
VIVID_CHANNELS(BlendPinLight, BlendPinLightf)
VIVID_CHANNELS(BlendHardMix, BlendHardMixf)
VIVID_CHANNELS(BlendReflect, BlendReflectf)
#undef VIVID_CHANNELS

#define BlendOpacity(under, over, fn, opacity) mix((under), fn((under), (over)), (opacity))
#define BlendNormal(d, s) (s)
#define BlendLightenf(d, s) max((d), (s))
#define BlendDarkenf(d, s) min((d), (s))
#define BlendLighten(d, s) BlendLightenf(d, s)
#define BlendDarken(d, s) BlendDarkenf(d, s)
#define BlendLinearDodgef(d, s) ((d) + (s))
#define BlendLinearBurnf(d, s) max(0.0, ((d) + (s)) - 1.0)
#define BlendScreenf(d, s) (1.0 - (1.0 - (d)) * (1.0 - (s)))
#define BlendScreen(d, s) BlendScreenf(d, s)
#define BlendMultiply(d, s) ((d) * (s))
#define BlendAverage(d, s) (0.5 * ((d) + (s)))
#define BlendExclusion(d, s) (((d) + (s)) - ((d) + (d)) * (s))
#define BlendDifference(d, s) abs((s) - (d))

vec3 BlendLinearDodge(vec3 d, vec3 s) { return min(d + s, vec3(1.0, 1.0, 1.0)); }
vec3 BlendAdd(vec3 d, vec3 s) { return BlendLinearDodge(d, s); }
vec3 BlendLinearBurn(vec3 d, vec3 s) { return BlendLinearBurnf(d, s); }
vec3 BlendSubstract(vec3 d, vec3 s) { return BlendLinearBurn(d, s); }
vec3 BlendHardLight(vec3 d, vec3 s) { return BlendOverlay(s, d); }
vec3 BlendGlow(vec3 d, vec3 s) { return BlendReflect(s, d); }
vec3 BlendNegation(vec3 d, vec3 s) { return 1.0 - abs((1.0 - d) - s); }
vec3 BlendPhoenix(vec3 d, vec3 s) {
    vec3 darker = min(d, s);
    vec3 lighter = max(d, s);
    return (darker - lighter) + 1.0;
}
vec3 BlendTint(vec3 d, vec3 s) { return s * max(d.r, max(d.g, d.b)); }

vec3 BlendHue(vec3 d, vec3 s) {
    vec3 hsl = RGBToHSL(d);
    hsl.x = RGBToHSL(s).x;
    return HSLToRGB(hsl);
}
vec3 BlendSaturation(vec3 d, vec3 s) {
    vec3 hsl = RGBToHSL(d);
    hsl.y = RGBToHSL(s).y;
    return HSLToRGB(hsl);
}
vec3 BlendLuminosity(vec3 d, vec3 s) {
    vec3 hsl = RGBToHSL(d);
    hsl.z = RGBToHSL(s).z;
    return HSLToRGB(hsl);
}
vec3 BlendColor(vec3 d, vec3 s) { return BlendLuminosity(s, d); }

vec3 vividMixColor(vec3 d, vec3 s) {
#if BLENDMODE == 1 || BLENDMODE == 5
    return BlendDarken(d, s);
#elif BLENDMODE == 2
    return BlendMultiply(d, s);
#elif BLENDMODE == 3
    return BlendColorBurn(d, s);
#elif BLENDMODE == 4 || BLENDMODE == 20
    return BlendLinearBurn(d, s);
#elif BLENDMODE == 6 || BLENDMODE == 10
    return BlendLighten(d, s);
#elif BLENDMODE == 7
    return BlendScreen(d, s);
#elif BLENDMODE == 8
    return BlendColorDodge(d, s);
#elif BLENDMODE == 9
    return BlendAdd(d, s);
#elif BLENDMODE == 11
    return BlendOverlay(d, s);
#elif BLENDMODE == 12
    return BlendSoftLight(d, s);
#elif BLENDMODE == 13
    return BlendHardLight(d, s);
#elif BLENDMODE == 14
    return BlendVividLight(d, s);
#elif BLENDMODE == 15
    return BlendLinearLight(d, s);
#elif BLENDMODE == 16
    return BlendPinLight(d, s);
#elif BLENDMODE == 17
    return BlendHardMix(d, s);
#elif BLENDMODE == 18
    return BlendDifference(d, s);
#elif BLENDMODE == 19
    return BlendExclusion(d, s);
#elif BLENDMODE == 21
    return BlendReflect(d, s);
#elif BLENDMODE == 22
    return BlendGlow(d, s);
#elif BLENDMODE == 23
    return BlendPhoenix(d, s);
#elif BLENDMODE == 24
    return BlendAverage(d, s);
#elif BLENDMODE == 25
    return BlendNegation(d, s);
#elif BLENDMODE == 26
    return BlendHue(d, s);
#elif BLENDMODE == 27
    return BlendSaturation(d, s);
#elif BLENDMODE == 28
    return BlendColor(d, s);
#elif BLENDMODE == 29
    return BlendLuminosity(d, s);
#elif BLENDMODE == 30
    return BlendTint(d, s);
#elif BLENDMODE == 32
    return d + d * s;
#else
    return s;
#endif
}

// Material combos select the operation at compile time. Keep the public
// mode argument for effects which also pass a mode at the call site.
vec3 ApplyBlending(int mode, vec3 dst, vec3 src, float opacity) {
#if BLENDMODE == 5 || BLENDMODE == 10
    return vividMixColor(dst, src);
#elif BLENDMODE == 31
    return dst + src * opacity;
#else
    return mix(dst, vividMixColor(dst, src), opacity);
#endif
}
#endif
