// [COMBO] {"combo":"PERSPECTIVE","default":0}
#include "common_perspective.h"

#if PERSPECTIVE == 1
uniform vec2 g_Point0; // {"material":"point0","default":"0 0"}
uniform vec2 g_Point1; // {"material":"point1","default":"1 0"}
uniform vec2 g_Point2; // {"material":"point2","default":"1 1"}
uniform vec2 g_Point3; // {"material":"point3","default":"0 1"}

mat3 vividQuad() {
    return squareToQuad(g_Point0, g_Point1, g_Point2, g_Point3);
}
#endif
