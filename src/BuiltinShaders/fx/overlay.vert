#include "fx/overlay.h"
uniform float g_TextureReductionScale;
#if NUMBLENDTEXTURES >= 2
uniform vec4 g_Texture2Resolution;
varying vec2 v_Second;
#endif
#if NUMBLENDTEXTURES >= 3
uniform vec4 g_Texture3Resolution;
varying vec2 v_Third;
#endif
#if NUMBLENDTEXTURES >= 4
uniform vec4 g_Texture4Resolution;
varying vec2 v_Fourth;
#endif
#if NUMBLENDTEXTURES >= 5
uniform vec4 g_Texture5Resolution;
varying vec2 v_Fifth;
#endif
#if NUMBLENDTEXTURES >= 6
uniform vec4 g_Texture6Resolution;
varying vec2 v_Sixth;
#endif

void main() {
    gl_Position = vividOverlayVertex(g_BlendOffset / g_TextureReductionScale);
#if NUMBLENDTEXTURES >= 2
    v_Second = vividContent(g_Texture2Resolution);
#endif
#if NUMBLENDTEXTURES >= 3
    v_Third = vividContent(g_Texture3Resolution);
#endif
#if NUMBLENDTEXTURES >= 4
    v_Fourth = vividContent(g_Texture4Resolution);
#endif
#if NUMBLENDTEXTURES >= 5
    v_Fifth = vividContent(g_Texture5Resolution);
#endif
#if NUMBLENDTEXTURES >= 6
    v_Sixth = vividContent(g_Texture6Resolution);
#endif
}
