#ifndef VIVID_LAYER_INCLUDED
#define VIVID_LAYER_INCLUDED
#include "vivid_skin.h"

uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#if SPRITESHEET
uniform vec4 g_Texture0Rotation;
uniform vec2 g_Texture0Translation;
#endif
#if SKINNING_ALPHA
varying float v_Opacity;
#endif

vec4 vividLayerVertex() {
    vec3 local = a_Position;
#if SKINNING
    local = mul(vec4(local, 1.0), vividPose());
#endif
#if SKINNING_ALPHA
    v_Opacity = vividOpacity();
#endif
#if SPRITESHEET
    v_Uv = g_Texture0Translation + g_Texture0Rotation.xy * a_TexCoord.x
                              + g_Texture0Rotation.zw * a_TexCoord.y;
#else
    v_Uv = a_TexCoord;
#endif
    return mul(vec4(local, 1.0), g_ModelViewProjectionMatrix);
}
#endif
