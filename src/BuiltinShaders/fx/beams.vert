#include "common_perspective.h"
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec2 g_Point0; // {"material":"point0","default":"0.67728 0.01297"}
uniform vec2 g_Point1; // {"material":"point1","default":"0.76007 0.14043"}
uniform vec2 g_Point2; // {"material":"point2","default":"0.46654 1.09592"}
uniform vec2 g_Point3; // {"material":"point3","default":"0.16363 0.44881"}
varying vec4 v_Layer;
varying vec3 v_Ray;
#if MASK
uniform vec4 g_Texture3Resolution;
#endif

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    mat3 quad = squareToQuad(g_Point0, g_Point1, g_Point2, g_Point3);
    v_Ray = mul(vec3(a_TexCoord, 1.0), inverse(quad));
    v_Layer = a_TexCoord.xyxy;
#if MASK
    v_Layer.zw = a_TexCoord * g_Texture3Resolution.zw / g_Texture3Resolution.xy;
#endif
}
