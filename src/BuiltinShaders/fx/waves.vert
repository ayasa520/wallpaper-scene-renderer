// [COMBO] {"combo":"DUALWAVES","default":0}
#include "common.h"
#include "fx/quad.h"
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
uniform vec4 g_Texture2Resolution;
uniform float g_Direction; // {"material":"direction","default":0}
uniform float g_Direction2; // {"material":"direction2","default":0}
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec4 v_Layer;
varying vec2 v_Axis;
#if DUALWAVES
varying vec2 v_CrossAxis;
#endif
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    vec2 maskUV = a_TexCoord;
#if MASK
    maskUV *= g_Texture1Resolution.zw / g_Texture1Resolution.xy;
#elif TIMEOFFSET
    maskUV *= g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
    v_Layer = vec4(a_TexCoord, maskUV);
    v_Axis = rotateVec2(vec2(0.0, 1.0), g_Direction);
#if DUALWAVES
    v_CrossAxis = rotateVec2(vec2(0.0, 1.0), g_Direction2);
#endif
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#endif
}
