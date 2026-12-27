// [COMBO] {"combo":"BLENDMODE","default":32}
#include "common_blending.h"
uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform vec4 g_Texture0Resolution;
uniform float g_GlitterScale; // {"material":"scale","default":1}
uniform float g_GlitterOpacity; // {"material":"alpha","default":1}
uniform vec3 g_GlitterColor; // {"material":"color","default":"1 1 1"}
varying vec4 v_Layer;

void main() {
    vec2 uv = v_Layer.xy * vec2(g_Texture0Resolution.x / g_Texture0Resolution.y, 1.0);
    vec3 tint = g_GlitterColor * texSample2D(g_Texture1, uv * g_GlitterScale).r;
    float amount = g_GlitterOpacity;
#if MASK
    amount *= texSample2D(g_Texture2, v_Layer.zw).r;
#endif
    vec4 base = texSample2D(g_Texture0, v_Layer.xy);
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, base.rgb, tint, amount), base.a);
}
