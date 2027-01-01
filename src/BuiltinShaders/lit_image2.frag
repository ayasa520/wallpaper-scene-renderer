uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP","format":"rg88","formatcombo":true,"mode":"normal"}
#ifdef VERSION
uniform vec4 g_Color4;
#else
uniform float g_Brightness; // {"material":"Brightness","default":1}
uniform float g_UserAlpha; // {"material":"Alpha","default":1}
#endif
uniform vec3 g_LightAmbientColor;
varying vec4 v_Uv;
varying vec3 v_Normal;
varying vec4 v_LampA;
varying vec4 v_LampB;
varying vec4 v_LampC;
#include "layers/packed_light.h"

#include "vivid_resample.h"
void main() {
    vec4 base = vividSampleColor(v_Uv.xy);
#ifdef VERSION
    base *= g_Color4;
#else
    base *= vec4(g_Brightness, g_Brightness, g_Brightness, g_UserAlpha);
#endif
    vec4 surface = vividSurface(v_Uv.zw);
#if NORMALMAP
    vec3 n = vividLayerNormal(texSample2D(g_Texture1, v_Uv.xy).rg);
#else
    vec3 n = normalize(v_Normal);
#endif
    vec3 light = vividPackedLight(n, base.rgb, surface);
    vec3 ambient = max(g_LightAmbientColor, vec3(0.001, 0.001, 0.001));
    vec3 shaded = vividFinishSurface(base.rgb, surface, light, ambient);
    gl_FragColor = vec4(vividOverbright(shaded, surface.w), base.a);
    ApplyAlphaToCoverage(gl_FragColor.a);
}
