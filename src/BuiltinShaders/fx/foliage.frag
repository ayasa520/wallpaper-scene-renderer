// [COMBO] {"combo":"MODE","default":0}
#include "fx/breeze.h"
uniform sampler2D g_Texture0;
#if MODE == 0
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform sampler2D g_Texture2; // {"default":"util/noise"}
varying vec4 v_Field;
varying vec3 v_Sway;
#endif
uniform float g_Phase; // {"material":"phase","default":0.5}
uniform float g_Speed; // {"material":"speeduv","default":5}
varying vec4 v_Layer;

void main() {
    vec2 uv = v_Layer.xy;
#if MODE == 0
    float randomAngle = texSample2D(g_Texture2, v_Field.xy).g * M_PI * 2.0;
    float start = (randomAngle + v_Sway.x * 10.0 + v_Sway.y * 5.0) * g_Phase;
    float gain = v_Sway.z;
#if MASK
    gain *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    vec2 motion = vividBreeze(g_Speed * g_Time, start, gain);
    uv = vec2(v_Field.z * motion.x, v_Field.w * motion.y) + uv;
#endif
    gl_FragColor = texSample2D(g_Texture0, uv);
}
