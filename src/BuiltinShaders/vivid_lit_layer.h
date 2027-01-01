#ifndef VIVID_LIT_LAYER_INCLUDED
#define VIVID_LIT_LAYER_INCLUDED
#include "vivid_coverage.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP","format":"rg88","formatcombo":true,"mode":"normal"}
uniform vec4 g_Color4;
uniform vec3 g_SpecularTint; // {"default":"1 1 1","material":"speculartint","type":"color"}
uniform vec3 g_LightAmbientColor;
varying vec4 v_Uv;
varying vec3 v_World;
varying vec3 v_Normal;
varying vec3 v_Eye;
#if NORMALMAP
varying vec3 v_U;
varying vec3 v_V;
#endif

vec3 layerNormal() {
#if NORMALMAP
    vec3 local = vividLayerNormal(texSample2D(g_Texture1, v_Uv.xy).rg);
    return mul(local, mat3(v_U, v_V, v_Normal));
#else
    return normalize(v_Normal);
#endif
}

#include "vivid_resample.h"
void main() {
    vec4 base = vividSampleColor(v_Uv.xy) * g_Color4;
    vec4 surface = vividSurface(v_Uv.zw);
#if SCENE_ORTHO
    vec3 view = vec3(0.0, 0.0, 1.0);
#else
    vec3 view = normalize(v_Eye);
#endif
    vec3 shaded = vividShade(base.rgb, surface, v_World, layerNormal(),
                             view, g_SpecularTint, g_LightAmbientColor);
    gl_FragColor = vec4(vividOverbright(shaded, surface.w), base.a);
    ApplyAlphaToCoverage(gl_FragColor.a);
}

#endif
