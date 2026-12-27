// [COMBO] {"combo":"CASTER","default":0}
// [COMBO] {"combo":"SAMPLES","default":0}
#include "common.h"
#if SAMPLES == 1
#define VIVID_LIGHT_SAMPLES 50
#else
#define VIVID_LIGHT_SAMPLES 30
#endif
#include "fx/ray_integral.h"
uniform float g_Length; // {"material":"raylength","default":0.5}
uniform float g_Direction; // {"material":"direction","default":3.14159265358,"conversion":"rad2deg"}
uniform vec2 g_Center; // {"material":"center","default":"0.5 0.5"}
varying vec2 v_Uv;

void main() {
#if CASTER == 0
    vec2 ray = g_Center - v_Uv;
#else
    vec2 ray = rotateVec2(vec2(0.0, -0.5), g_Direction - M_PI);
#endif
    gl_FragColor = vividRadiance(vividRay(v_Uv, ray, g_Length));
}
