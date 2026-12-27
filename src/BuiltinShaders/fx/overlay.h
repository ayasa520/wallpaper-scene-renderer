#include "common.h"
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture1Resolution;
uniform vec4 g_Texture7Resolution;
uniform vec2 g_BlendOffset; // {"material":"blendoffset","default":"0 0"}
uniform float g_BlendAngle; // {"material":"blendangle","default":0}
uniform float g_BlendScale; // {"material":"blendscale","default":1}
varying vec4 v_Layer;
#if OPACITYMASK
varying vec2 v_OpacityUV;
#endif

vec2 vividContent(vec4 extent) {
    return a_TexCoord * extent.zw / extent.xy;
}

vec4 vividOverlayVertex(vec2 displacement) {
    vec2 detail = vividContent(g_Texture1Resolution);
#if TRANSFORMUV
    vec2 base = g_Texture0Resolution.zw;
    vec2 image = g_Texture1Resolution.zw;
    vec2 anchor = (displacement - (base - image) * 0.5) / base;
    vec2 centered = (detail - anchor) - 0.5;
    detail = rotateVec2(centered, g_BlendAngle) * ((base / image) / g_BlendScale) + 0.5;
#endif
    v_Layer = vec4(a_TexCoord, detail);
#if OPACITYMASK
    v_OpacityUV = vividContent(g_Texture7Resolution);
#endif
    return mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
