// [COMBO] {"combo":"BLENDMODE","default":31}
// [COMBO] {"combo":"RENDERING","default":0}
// [COMBO] {"combo":"OPAQUE","default":0}
// [COMBO] {"combo":"WRITEALPHA","default":1}
// [COMBO] {"combo":"LIGHTING","default":0}
#include "vivid_light_resources.h"
#include "common_pbr_2.h"
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2;
uniform sampler2D g_Texture3; // {"default":"gradient/gradient_fire"}
uniform sampler2D g_Texture4;
uniform float u_Brightness; // {"material":"brightness","default":1}
uniform float u_Alpha; // {"material":"opacity","default":1}
uniform float u_Feather; // {"material":"feather","default":1}
uniform float u_HueShift; // {"material":"hue","default":0}
uniform float u_Roughness; // {"material":"roughness","default":0.5}
uniform float u_Metallic; // {"material":"metallic","default":0.5}
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif
#if LIGHTING
varying vec3 v_Surface;
uniform vec3 g_LightAmbientColor;
#endif
#if LIGHTING
#require LightingV1
#endif

vec4 vividFluidColor(vec2 uv) {
    vec4 ink = texSample2D(g_Texture0, uv);
#if RENDERING == 0
    vec4 fire = texSample2D(g_Texture3, vec2(ink.r, 0.5));
    vec3 hsv = rgb2hsv(fire.rgb);
    hsv.x += u_HueShift;
    ink.rgb = hsv2rgb(hsv) * u_Brightness;
    ink.a *= fire.a;
#elif RENDERING == 1
    ink.rgb *= u_Brightness;
#elif RENDERING == 2
    ink.rgb = (ink.rgb * u_Brightness) / (ink.a + 0.00001);
#endif
#if RENDERING == 3
#if LIGHTING
    vec2 offset = texSample2D(g_Texture2, uv).xy * 2.0 - 1.0;
#else
    float height = texSample2D(g_Texture4, uv).r;
    vec2 slope = vec2(ddx(height), ddy(height));
    vec2 offset = sign(slope) * smoothstep(CAST2(0.01), CAST2(10.0), abs(slope));
#endif
    return vec4(texSample2D(g_Texture1, v_Uv - offset).rgb, 1.0);
#else
    ink.a = smoothstep(0.0, u_Feather, ink.a);
    return ink;
#endif
}

void main() {
#if QFXFOGDENSITY && !VIVID_LEGACY_EFFECTS
    float density = texSample2D(g_Texture0, v_Uv).a;
    gl_FragColor = vec4(CAST3(density), 1.0);
#else
    vec2 uv = v_Uv;
    float coverage = 1.0;
#if PERSPECTIVE == 1
    uv = v_Mapped.xy / v_Mapped.z;
    vec2 inside = step(abs(uv - 0.5), CAST2(0.5));
    coverage = inside.x * inside.y;
#endif
    vec4 color = vividFluidColor(uv);
    color.a *= coverage;
#if LIGHTING
    vec3 normal = normalize(texSample2D(g_Texture2, uv).rgb * 2.0 - 1.0);
    vec3 specular = mix(CAST3(0.04), color.rgb, u_Metallic);
    vec3 incident = PerformLighting_V1(v_Surface, color.rgb, normal, vec3(0.0, 0.0, 1.0),
                                       CAST3(1.0), specular, u_Roughness, u_Metallic);
    color.rgb = CombineLighting(incident, max(CAST3(0.001), g_LightAmbientColor) * color.rgb);
#endif
#if OPAQUE
    color.a = 1.0;
#else
    vec4 background = texSample2D(g_Texture1, v_Uv);
#if BLENDMODE == 0
    color = mix(background, color, saturate(color.a) * u_Alpha);
#else
    color.rgb = ApplyBlending(BLENDMODE, background.rgb, color.rgb, color.a * u_Alpha);
#endif
#if WRITEALPHA
    color.a = saturate(background.a + color.a);
#else
    color.a = background.a;
#endif
#endif
    gl_FragColor = color;
#endif
}
