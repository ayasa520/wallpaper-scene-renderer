#include "common_fragment.h"
#include "vivid_coverage.h"
uniform sampler2D g_Texture0;
uniform vec4 g_Color4;
uniform vec3 g_TintColor; // {"material":"color","type":"color","default":"1 1 1"}
uniform float g_TintAlpha; // {"material":"alpha","default":1}
uniform float g_Brightness; // {"material":"brightness","default":1}
varying vec2 v_Uv;

void main() {
    vec4 tint = vec4(g_TintColor, g_TintAlpha);
    vec4 sprite = (texSample2D(g_Texture0, v_Uv) * tint) * g_Color4;
#if HDR
    sprite.rgb *= g_Brightness;
#endif
    ApplyAlphaToCoverage(sprite.a);
    PrepareNativeBlending(sprite);
    gl_FragColor = sprite;
}
