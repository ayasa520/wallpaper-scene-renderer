// [COMBO] {"combo":"ELLIPTICAL","default":1}
// [COMBO] {"combo":"NOISE","default":0}
#include "common.h"
uniform vec2 g_SpinCenter; // {"material":"center","default":"0.5 0.5"}
uniform float g_Axis; // {"material":"angle","default":0}
uniform float g_Ratio; // {"material":"ratio","default":1}

vec2 vividOrbitSpace(vec2 uv, float aspect) {
    vec2 p = (uv - g_SpinCenter) * vec2(aspect, 1.0);
#if ELLIPTICAL
    p = rotateVec2(p, g_Axis);
    p.x *= g_Ratio;
#endif
    return p;
}

vec2 vividOrbitUV(vec2 pos, float aspect) {
#if ELLIPTICAL
    pos.x /= g_Ratio;
    pos = rotateVec2(pos, -g_Axis);
#endif
    pos.x /= aspect;
    return g_SpinCenter + pos;
}
