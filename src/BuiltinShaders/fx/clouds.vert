#include "fx/quad.h"
uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture2Resolution;
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#else
uniform float g_Time;
uniform vec2 g_CloudSpeeds; // {"material":"speed","default":"0.01 -0.02"}
uniform vec4 g_CloudScales; // {"material":"scale","default":"1.3 1.3 0.5 0.5"}
varying vec4 v_Clouds;
#endif

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy);
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#else
    float aspect = g_Texture0Resolution.z / g_Texture0Resolution.w;
    vec4 uv = (a_TexCoord.xyxy + g_Time * g_CloudSpeeds.xxyy) * g_CloudScales;
    v_Clouds = vec4(uv.x * aspect, uv.y, -uv.w, uv.z * aspect);
#endif
}
