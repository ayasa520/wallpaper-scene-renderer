// [COMBO] {"combo":"BLENDMODE","default":9}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform float g_ReflectionAlpha; // {"material":"alpha","default":1}
varying vec4 v_Layer;
varying vec3 v_Mirror;

void main() {
    vec2 uv = v_Mirror.xy;
    float coverage = 1.0;
#if MASK
    coverage = texSample2D(g_Texture1, v_Layer.zw).r;
#endif
#if PERSPECTIVE
    uv /= v_Mirror.z;
    uv.y = 1.0 - uv.y;
    vec2 edge = abs(uv - 0.5);
    coverage *= step(max(edge.x, edge.y), 0.5);
#endif
    vec4 front = texSample2D(g_Texture0, v_Layer.xy);
    vec4 back = texSample2D(g_Texture0, uv);
    vec3 rgb = ApplyBlending(BLENDMODE, front.rgb, back.rgb, coverage * g_ReflectionAlpha);
    float alpha = front.a + back.a * coverage * g_ReflectionAlpha;
    gl_FragColor = vec4(rgb, min(alpha, 1.0));
}
