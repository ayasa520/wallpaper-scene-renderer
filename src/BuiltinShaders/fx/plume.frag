// [COMBO] {"combo":"BLENDMODE","default":22}
// [COMBO] {"combo":"WRITEALPHA","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/clouds_256"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform float g_NitroAlpha; // {"material":"multiply","default":1}
uniform vec3 g_NitroColor0; // {"material":"colorstart","default":"0 0.5 1"}
uniform vec3 g_NitroColor1; // {"material":"colorend","default":"1 1 1"}
uniform vec2 g_NitroRanges; // {"material":"bounds","default":"0.3 0.25"}
uniform float g_NitroLOD; // {"material":"smoothness","default":1}
varying vec4 v_Layer;
varying vec4 v_Clouds;
#if MASK
varying vec2 v_Mask;
#endif

float vividPlume(float left, float right, float noise) {
    vec2 bounds = g_NitroRanges;
    float up = smoothstep(bounds.y, bounds.x, left * right);
    float down = smoothstep(bounds.x, bounds.y, left * right);
    float contour = smoothstep(left, right, 0.1 + 0.8 * noise);
    return contour * (up * down) * 4.0;
}

void main() {
    float heat = vividPlume(texSample2DLod(g_Texture1, v_Clouds.xy, g_NitroLOD).r,
                            texSample2DLod(g_Texture1, v_Clouds.zw, g_NitroLOD).r,
                            texSample2D(g_Texture1, v_Layer.xy).r);
    vec3 flame = mix(g_NitroColor0, g_NitroColor1, heat);
    float opacity = heat * g_NitroAlpha;
#if MASK
    opacity *= texSample2D(g_Texture2, v_Mask).r;
#endif
    vec4 base = texSample2D(g_Texture0, v_Layer.xy);
    vec3 rgb = ApplyBlending(BLENDMODE, base.rgb, flame, opacity);
#if WRITEALPHA
    base.a = opacity;
#endif
    rgb = max(0.0, rgb);
    gl_FragColor = vec4(rgb, base.a);
}
