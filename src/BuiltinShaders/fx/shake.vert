#include "fx/audio.h"
uniform vec2 g_AudioBounds; // {"material":"audiobounds","default":"0 1.2"}
uniform vec2 g_Bounds; // {"material":"bounds","default":"0 1"}
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
uniform vec4 g_Texture3Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
varying vec2 v_Range;
#if MASK
varying vec4 v_Mask;
#endif

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
    v_Range = vec2(g_Bounds.x, 1.0 / (g_Bounds.y - g_Bounds.x));
#if AUDIOPROCESSING
    v_Response = vividBandAmplitude(g_AudioBounds);
#endif
#if MASK
    vec2 visible = g_Texture3Resolution.zw;
    vec2 extent = g_Texture3Resolution.xy;
    v_Mask = vec4(a_TexCoord * visible / extent, visible / extent);
#endif
}
