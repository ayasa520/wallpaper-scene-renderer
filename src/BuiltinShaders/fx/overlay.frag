// [COMBO] {"combo":"BLENDMODE","default":2}
// [COMBO] {"combo":"NUMBLENDTEXTURES","default":1}
#include "fx/overlay_color.h"
uniform sampler2D g_Texture7; // {"mode":"opacitymask","combo":"OPACITYMASK","default":"util/white"}
#if NUMBLENDTEXTURES >= 2
varying vec2 v_Second;
uniform sampler2D g_Texture2; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply2; // {"material":"multiply2","default":1}
#endif
#if NUMBLENDTEXTURES >= 3
varying vec2 v_Third;
uniform sampler2D g_Texture3; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply3; // {"material":"multiply3","default":1}
#endif
#if NUMBLENDTEXTURES >= 4
varying vec2 v_Fourth;
uniform sampler2D g_Texture4; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply4; // {"material":"multiply4","default":1}
#endif
#if NUMBLENDTEXTURES >= 5
varying vec2 v_Fifth;
uniform sampler2D g_Texture5; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply5; // {"material":"multiply5","default":1}
#endif
#if NUMBLENDTEXTURES >= 6
varying vec2 v_Sixth;
uniform sampler2D g_Texture6; // {"mode":"rgbmask","default":"util/white"}
uniform float g_Multiply6; // {"material":"multiply6","default":1}
#endif

void main() {
    vec2 uv = vividDetailUV();
    float weight = vividDetailCoverage(uv);
#if OPACITYMASK
    weight *= texSample2D(g_Texture7, v_OpacityUV).r;
#endif
    vec4 pixel = vividOverlay(texSample2D(g_Texture0, v_Layer.xy),
                              texSample2D(g_Texture1, uv), weight * g_Multiply);
#if NUMBLENDTEXTURES >= 2
    pixel = vividOverlay(pixel, texSample2D(g_Texture2, frac(v_Second)), weight * g_Multiply2);
#endif
#if NUMBLENDTEXTURES >= 3
    pixel = vividOverlay(pixel, texSample2D(g_Texture3, frac(v_Third)), weight * g_Multiply3);
#endif
#if NUMBLENDTEXTURES >= 4
    pixel = vividOverlay(pixel, texSample2D(g_Texture4, frac(v_Fourth)), weight * g_Multiply4);
#endif
#if NUMBLENDTEXTURES >= 5
    pixel = vividOverlay(pixel, texSample2D(g_Texture5, frac(v_Fifth)), weight * g_Multiply5);
#endif
#if NUMBLENDTEXTURES >= 6
    pixel = vividOverlay(pixel, texSample2D(g_Texture6, frac(v_Sixth)), weight * g_Multiply6);
#endif
    gl_FragColor = pixel;
}
