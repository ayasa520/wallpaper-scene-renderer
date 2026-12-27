#include "common.h"
uniform float g_Time;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"TIMEOFFSET","default":"util/black"}
uniform float g_Speed; // {"material":"speed","default":5}
uniform float g_Scale; // {"material":"scale","default":200}
uniform float g_Exponent; // {"material":"exponent","default":1}
uniform float g_Strength; // {"material":"strength","default":0.1}
uniform float g_Speed2; // {"material":"speed2","default":3}
uniform float g_Scale2; // {"material":"scale2","default":66}
uniform float g_Offset2; // {"material":"offset2","default":0}
uniform float g_Exponent2; // {"material":"exponent2","default":1}
varying vec4 v_Layer;
varying vec2 v_Axis;
#if DUALWAVES
varying vec2 v_CrossAxis;
#endif
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

float vividWaveShape(float phase, float power) {
    float crest = sin(phase);
    return pow(abs(crest), power) * sign(crest);
}

void main() {
    vec2 uv = v_Layer.xy;
    float visible = 1.0;
#if PERSPECTIVE == 1
    uv = v_Mapped.xy / v_Mapped.z;
    visible = step(0.0, v_Mapped.z);
#endif
    float offset = 0.0;
#if TIMEOFFSET
    offset = texSample2D(g_Texture2, v_Layer.zw).r * M_PI_2;
#endif
    float phase = g_Time * g_Speed + dot(uv, v_Axis) * g_Scale;
    float height = vividWaveShape(phase * visible + offset, g_Exponent);
#if DUALWAVES
    float secondary = (g_Time + g_Offset2) * g_Speed2 + dot(uv, v_CrossAxis) * g_Scale2;
    height *= vividWaveShape(secondary * visible + offset, g_Exponent2);
#endif
    vec2 displacement = height * vec2(v_Axis.y, -v_Axis.x) * (g_Strength * g_Strength);
#if MASK
    displacement *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    gl_FragColor = texSample2D(g_Texture0, v_Layer.xy + displacement);
}
