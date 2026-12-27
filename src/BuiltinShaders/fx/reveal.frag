// [COMBO] {"combo":"BLENDMODE","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/white"}
uniform sampler2D g_Texture2; // {"default":"particle/halo_6"}
uniform sampler2D g_Texture3; // {"combo":"OPACITYMASK","mode":"opacitymask"}
uniform float g_Multiply; // {"material":"multiply","default":1}
varying vec4 v_Layer;
varying vec3 v_Center;
varying vec2 v_Zoom;
#if OPACITYMASK
varying vec2 v_Opacity;
#endif

void main() {
    vec2 surface = vec2(v_Layer.x, 1.0 - v_Layer.y);
    vec2 p = saturate(surface - v_Center.xy / v_Center.z) - 0.5;
    vec2 brushUv = 0.5 + p * (v_Zoom.x * vec2(1.0, v_Zoom.y));
    vec4 brush = texSample2D(g_Texture2, brushUv);
    vec4 under = texSample2D(g_Texture1, v_Layer.zw);
    float amount = under.a * g_Multiply;
#if OPACITYMASK
    amount *= texSample2D(g_Texture3, v_Opacity).r;
#endif
    vec4 top = texSample2D(g_Texture0, v_Layer.xy);
    top.rgb = ApplyBlending(BLENDMODE, top.rgb, under.rgb, amount * (brush.r * brush.a));
    gl_FragColor = top;
}
