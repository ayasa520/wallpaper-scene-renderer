#ifndef VIVID_COMPOSITE_INCLUDED
#define VIVID_COMPOSITE_INCLUDED
#include "common.h"
#include "common_blending.h"

uniform float g_CompositeAlpha; // {"default":1,"material":"compositealpha"}
uniform vec3 g_CompositeColor; // {"default":"1 1 1","material":"compositecolor","type":"color"}
uniform vec2 g_CompositeOffset; // {"default":"0 0","material":"compositeoffset"}

vec2 ApplyCompositeOffset(vec2 uv, vec2 size) {
#if COMPOSITE
    uv += g_CompositeOffset / size;
#endif
    return uv;
}

vec4 ApplyComposite(vec4 dst, vec4 src) {
#if COMPOSITEMONO == 1
    float gray = greyscale(src.rgb);
    src.rgb = vec3(gray, gray, gray);
#endif
    src.rgb *= g_CompositeColor;
#if COMPOSITE == 1
    float coverage = src.a * saturate(g_CompositeAlpha);
    vec3 rgb = ApplyBlending(BLENDMODE, dst.rgb, src.rgb, src.a * g_CompositeAlpha);
    return vec4(rgb, max(dst.a, coverage));
#elif COMPOSITE == 2 || COMPOSITE == 3
    src.a *= saturate(g_CompositeAlpha);
#if COMPOSITE == 2
    src = mix(src, dst, dst.a);
#else
    src.a *= 1.0 - dst.a;
#endif
#endif
    return src;
}
#endif
