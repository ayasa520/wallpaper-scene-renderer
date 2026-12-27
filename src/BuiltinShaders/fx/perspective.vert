#include "common_perspective.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec2 g_Point0; // {"material":"point0","default":"0 0"}
uniform vec2 g_Point1; // {"material":"point1","default":"1 0"}
uniform vec2 g_Point2; // {"material":"point2","default":"1 1"}
uniform vec2 g_Point3; // {"material":"point3","default":"0 1"}
varying vec3 v_Mapped;

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    mat3 corners = squareToQuad(g_Point0, g_Point1, g_Point2, g_Point3);
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(corners));
}
