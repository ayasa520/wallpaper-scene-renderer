#include "common_fragment.h"
varying vec2 v_Uv;
uniform sampler2D g_Texture0;
uniform vec4 g_Color4;
#if MSDF
uniform vec4 g_Texture0Resolution;
uniform vec4 g_RenderVar0;
uniform vec4 g_RenderVar1;
uniform vec4 g_RenderVar2;
uniform vec4 g_RenderVar3;
#if COLORFONT
uniform sampler2D g_Texture1;
#endif

float vividGlyphEdge(vec2 uv) {
    vec3 edges = texSample2D(g_Texture0, uv).rgb;
    return clamp(edges.b, min(edges.r, edges.g), max(edges.r, edges.g)) - 0.5;
}

float vividGlyphMask(float distancePx, float offset, float blur) {
    float x = distancePx + (0.5 + offset);
#if DROP_SHADOW_ENABLED || BLUR_ENABLED
    float radius = max(0.5, blur);
    return smoothstep(-radius, radius, x - 0.5);
#else
    return saturate(x);
#endif
}

vec4 vividGlyphFace() {
#if SHADOW_ONLY
    return CAST4(0.0);
#else
    float rangePx = g_RenderVar0.x;
    float width = g_RenderVar0.y;
    float softness = 0.0;
#if BLUR_ENABLED
    softness = g_RenderVar0.z;
#else
    vec2 dx = ddx(v_Uv);
    vec2 dy = ddy(v_Uv);
    vec2 footprint = sqrt(dx * dx + dy * dy);
    vec2 atlasRange = rangePx / g_Texture0Resolution.xy;
    rangePx = max(1.0, dot(atlasRange, 1.0 / footprint) * 0.5);
    width *= rangePx / g_RenderVar0.x;
#endif
    float edge = vividGlyphEdge(v_Uv) * rangePx;
    float opacity = vividGlyphMask(edge, 0.0, softness);
#if COLORFONT
    vec3 ink = texSample2D(g_Texture1, v_Uv).rgb;
#else
    vec3 ink = g_Color4.rgb;
#endif
#if OUTLINE_ENABLED
    ink = mix(g_RenderVar1.rgb, ink, opacity);
    opacity = vividGlyphMask(edge, width, softness);
#endif
    return vec4(ink, opacity * g_Color4.a);
#endif
}

#if DROP_SHADOW_ENABLED
vec4 vividGlyphShadow(vec4 face) {
    vec2 shift = vec2(g_RenderVar1.a, g_RenderVar2.a) / g_Texture0Resolution.xy;
    float shadowEdge = g_RenderVar0.x * vividGlyphEdge(v_Uv - shift);
    float width = 0.0;
#if OUTLINE_ENABLED
    width = g_RenderVar0.y;
#endif
    float cover = vividGlyphMask(shadowEdge, width, g_RenderVar0.w);
    float opacity = saturate(g_RenderVar3.x * cover) * g_Color4.a;
#if SHADOW_ONLY
    return vec4(g_RenderVar2.rgb, opacity);
#else
    float alpha = face.a + opacity * (1.0 - face.a);
    vec3 premul = face.rgb * face.a + g_RenderVar2.rgb * opacity * (1.0 - face.a);
    return vec4(premul / max(1e-6, alpha), alpha);
#endif
}
#endif
#endif

void main() {
#if MSDF
    vec4 glyph = vividGlyphFace();
#if DROP_SHADOW_ENABLED
    glyph = vividGlyphShadow(glyph);
#endif
#elif COLORFONT
    vec4 glyph = texSample2D(g_Texture0, v_Uv);
    glyph.a *= g_Color4.a;
#else
    vec4 glyph = g_Color4;
    glyph.a *= ConvertSampleR8(texSample2D(g_Texture0, v_Uv));
#endif
    gl_FragColor = glyph;
}
