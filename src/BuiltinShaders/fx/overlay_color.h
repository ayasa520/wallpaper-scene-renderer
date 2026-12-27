// [COMBO] {"combo":"TRANSFORMUV","default":0}
// [COMBO] {"combo":"TRANSFORMREPEAT","default":0}
// [COMBO] {"combo":"WRITEALPHA","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply; // {"material":"multiply","default":1}
uniform float g_AlphaMultiply; // {"material":"alpha","default":1}
varying vec4 v_Layer;
#if OPACITYMASK
varying vec2 v_OpacityUV;
#endif

vec2 vividDetailUV() {
#if TRANSFORMUV && TRANSFORMREPEAT
    return frac(v_Layer.zw);
#else
    return v_Layer.zw;
#endif
}

float vividDetailCoverage(vec2 uv) {
#if TRANSFORMUV && !TRANSFORMREPEAT
    vec2 inside = step(CAST2(0.0), uv) * step(uv, CAST2(1.0));
    return inside.x * inside.y;
#else
    return 1.0;
#endif
}

vec4 vividOverlay(vec4 dst, vec4 src, float weight) {
#if WRITEALPHA
    // Weight the covered parts in premultiplied space. Keep color in the
    // transparent remainder for subsequent effects that discard alpha.
    float dstPart = dst.a * (1.0 - weight);
    float srcPart = src.a * weight;
    float opacity = dstPart + srcPart;
    vec3 covered = dst.rgb * dst.a * (1.0 - weight) + src.rgb * src.a * weight;
    vec3 from = mix(src.rgb, dst.rgb, step(0.01, dst.a) * (1.0 - srcPart));
    vec3 to = mix(dst.rgb, src.rgb, step(0.01, src.a * (1.0 - dstPart)));
    return vec4(covered + mix(from, to, weight) * (1.0 - opacity), opacity);
#else
    return vec4(ApplyBlending(BLENDMODE, dst.rgb, src.rgb, weight * src.a), dst.a);
#endif
}
