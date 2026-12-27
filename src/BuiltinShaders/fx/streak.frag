// [COMBO] {"combo":"BLENDMODE","default":32}
// [COMBO] {"combo":"MODE","default":0}
#include "common.h"
#include "common_blending.h"
uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"OFFSET"}
uniform sampler2D g_Texture3; // {"default":"gradient/gradient_ferro_fluid"}
uniform float g_Time;
uniform float u_direction; // {"material":"ui_editor_properties_direction","default":1.57079632679,"conversion":"rad2deg"}
uniform float u_scale; // {"material":"ui_editor_properties_granularity","default":1}
uniform float u_speed; // {"material":"ui_editor_properties_speed","default":1}
uniform float u_delay; // {"material":"ui_editor_properties_delay","default":2}
uniform float u_width; // {"material":"ui_editor_properties_width","default":1}
uniform float u_amount; // {"material":"ui_editor_properties_brightness","default":1}
uniform float u_offset; // {"material":"ui_editor_properties_offset","default":0}
uniform float u_timeoffsetScale; // {"material":"ui_editor_properties_timescale","default":0.05}
uniform vec3 u_color; // {"material":"ui_editor_properties_color","default":"1 1 1"}
varying vec4 v_Layer;
#if OFFSET
varying vec2 v_Timing;
#endif

vec2 vividStreakUv(float lag) {
    vec2 p = rotateVec2(v_Layer.xy, 1.57079632679 - u_direction) * u_scale;
#if MODE == 1
    float travel = u_width * sin(u_speed * g_Time + lag);
#else
    float travel = u_speed * (g_Time + lag);
#endif
    p.x += u_offset + travel;
    p.x = saturate(frac(p.x / (u_scale * u_delay)) * u_scale * u_delay);
    return frac(p);
}

void main() {
    float lag = 0.0;
#if OFFSET
    lag = texSample2D(g_Texture2, v_Timing).r * u_timeoffsetScale;
#endif
    vec3 gradient = texSample2D(g_Texture3, vividStreakUv(lag)).rgb;
    vec4 base = texSample2D(g_Texture0, v_Layer.xy);
    vec3 highlight = gradient * u_color;
    vec3 glow = ApplyBlending(BLENDMODE, base.rgb, highlight, 1.0);
#if MASK
    gradient *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    gl_FragColor = vec4(mix(base.rgb, glow, gradient * u_amount), base.a);
}
