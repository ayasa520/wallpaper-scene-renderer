#include "common.h"
uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform sampler2D g_Texture2; // {"default":"util/perlin_256"}
uniform float u_amount; // {"material":"ui_editor_properties_amount","default":0.1}
uniform float u_direction; // {"material":"ui_editor_properties_direction","default":1.57079632679,"conversion":"rad2deg"}
varying vec4 v_Layer;
varying vec2 v_Wind;

void main() {
    float distanceUV = (2.0 * texSample2D(g_Texture2, v_Wind).x - 1.0) * u_amount;
#if MASK
    distanceUV *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    vec2 shift = rotateVec2(vec2(distanceUV, 0.0), u_direction + M_PI_HALF);
    vec2 source = v_Layer.xy + shift;
#if MASK
    source = mix(v_Layer.xy, source, texSample2D(g_Texture1, v_Layer.zw + shift).r);
#endif
    gl_FragColor = texSample2D(g_Texture0, source);
}
