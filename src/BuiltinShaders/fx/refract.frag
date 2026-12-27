#include "common_normal.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"","format":"normalmap","formatcombo":true}
uniform sampler2D g_Texture2; // {"combo":"MASK","mode":"opacitymask"}
varying vec4 v_Layer;
varying vec3 v_NormalMap;
#if MASK
varying vec2 v_Mask;
#endif

void main() {
    vec4 encoded = texSample2D(g_Texture1, v_NormalMap.xy);
    vec2 bend = DecompressNormalXY(encoded) * v_NormalMap.z;
#if MASK
    bend *= texSample2D(g_Texture2, v_Mask).r;
#endif
    gl_FragColor = texSample2D(g_Texture0, v_Layer.xy + bend);
}
