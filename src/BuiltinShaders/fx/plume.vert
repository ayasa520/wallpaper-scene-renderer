#include "fx/depth.h"
uniform vec4 g_Texture0Resolution;
uniform float g_Time;
uniform vec4 g_NitroSpeeds; // {"material":"speed","default":"-0.1 0.7 0.1 -0.5"}
uniform vec2 g_NitroScales; // {"material":"scale","default":"1 2"}
varying vec4 v_Clouds;

void main() {
    gl_Position = vividDepthVertex();
    vec4 p = a_TexCoord.xyxy * g_NitroScales.xxyy + g_NitroSpeeds * g_Time;
    float aspect = g_Texture0Resolution.z / g_Texture0Resolution.w;
    v_Clouds = vec4(p.x * aspect, p.y, -p.w, p.z * aspect);
}
