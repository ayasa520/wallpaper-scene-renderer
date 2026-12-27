// [COMBO] {"combo":"COMPOSITE","default":0}
// [COMBO] {"combo":"BLENDMODE","default":0}
// [COMBO] {"combo":"COMPOSITEMONO","default":0}
// [COMBO] {"combo":"BLURALPHA","default":1}
#include "common_composite.h"
varying vec4 v_Layer;
uniform vec4 g_Texture0Resolution;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform sampler2D g_Texture2;

void main() {
    vec4 original = texSample2D(g_Texture2, v_Layer.xy);
    vec2 uv = ApplyCompositeOffset(v_Layer.xy, g_Texture0Resolution.xy);
    vec4 filtered = texSample2D(g_Texture0, uv);
    filtered.rgb /= filtered.a > 0.0 ? filtered.a : 1.0;
    vec4 result = ApplyComposite(original, filtered);
#if MASK
    result = mix(original, result, texSample2D(g_Texture1, v_Layer.zw).r);
#endif
#if !BLURALPHA
    result.a = original.a;
#endif
    gl_FragColor = result;
}
