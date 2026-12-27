#include "fx/audio.h"
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture2Resolution;
uniform vec2 g_AudioBounds; // {"material":"audiobounds","default":"0.5 1"}
varying vec4 v_Layer;

void main() {
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
#if AUDIOPROCESSING
    v_Response = vividBandAmplitude(g_AudioBounds);
#endif
}
