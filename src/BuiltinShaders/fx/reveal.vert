#include "fx/layer.h"
uniform vec2 g_PointerPosition;
uniform vec4 g_Texture0Resolution;
uniform mat4 g_EffectTextureProjectionMatrixInverse;
uniform float g_PointerScale; // {"material":"size","default":0.2}
varying vec3 v_Center;
varying vec2 v_Zoom;
#if OPACITYMASK
uniform vec4 g_Texture3Resolution;
varying vec2 v_Opacity;
#endif

void main() {
    gl_Position = vividLayerVertex();
    vec2 window = vec2(g_PointerPosition.x, 1.0 - g_PointerPosition.y);
    vec4 clip = vec4(window * 2.0 - 1.0, 0.0, 1.0);
    vec4 local = mul(clip, g_EffectTextureProjectionMatrixInverse);
    v_Center = vec3(0.5 * local.xy, local.w);
    v_Zoom.x = mix(999.0, 1.0 / g_PointerScale, step(0.001, g_PointerScale));
    v_Zoom.y = -g_Texture0Resolution.y / g_Texture0Resolution.x;
#if OPACITYMASK
    v_Opacity = a_TexCoord * g_Texture3Resolution.zw / g_Texture3Resolution.xy;
#endif
}
