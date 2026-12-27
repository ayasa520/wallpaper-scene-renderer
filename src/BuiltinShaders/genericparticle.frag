uniform sampler2D g_Texture0; // {"default":"util/white"}
uniform float g_Overbright; // {"default": 1, "material": "ui_editor_properties_overbright"}
#if CUTOUT
uniform float g_CutoutStart; // {"default":0.1,"material":"ui_editor_properties_cutout_start"}
uniform float g_CutoutEnd; // {"default":0.2,"material":"ui_editor_properties_cutout_end"}
uniform float g_CutoutOpacity; // {"default":1,"material":"ui_editor_properties_cutout_opacity"}
#endif
#if REFRACT
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture3;
varying vec3 v_Projected;
varying vec4 v_Refraction;
#endif

varying vec4 v_Tint;
#if SPRITESHEET
varying vec4 v_Cells;
varying vec2 v_Factors;
#else
varying vec3 v_UvFade;
#endif

#include "common_fragment.h"
#include "vivid_coverage.h"

vec4 particleInk(vec2 coord) {
    return ConvertTexture0Format(texSample2D(g_Texture0, coord));
}

void main() {
#if SPRITESHEET
    vec2 uv = v_Cells.xy;
    vec4 texel = particleInk(uv);
#if SPRITESHEETBLEND
    texel = mix(texel, particleInk(v_Cells.zw), v_Factors.x);
#endif
    float fade = v_Factors.y;
#else
    vec2 uv = v_UvFade.xy;
    vec4 texel = particleInk(uv);
    float fade = v_UvFade.z;
#endif
    vec4 tinted = texel * v_Tint;
#if REFRACT
    vec4 normal = DecompressNormalWithMask(texSample2D(g_Texture1, uv));
    vec2 bend = v_Refraction.xy * normal.x + v_Refraction.zw * normal.y;
    vec2 center = (v_Projected.xy / v_Projected.z) * 0.5 + vec2(0.5, 0.5);
    vec2 sampleUV = center + bend * (normal.a * v_Tint.a);
    tinted.rgb *= texSample2D(g_Texture3, sampleUV).rgb;
#endif
    // Threshold the tinted texel before the distance fade so the edge of a
    // disappearing particle stays smooth even with a narrow cutout range.
#if CUTOUT
    tinted.a = g_CutoutOpacity * smoothstep(g_CutoutStart, g_CutoutEnd, tinted.a);
#endif
    float coverage = smoothstep(0.0, 1.0, fade);
    gl_FragColor = vec4(tinted.rgb * g_Overbright, tinted.a * coverage);
#if NATIVEBLENDPREP == 2
    gl_FragColor.a = vividCoverage(gl_FragColor.a);
#endif
    PrepareNativeBlending(gl_FragColor);
}
