// [COMBO] {"combo":"GREYSCALE","default":0}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform sampler2D g_Texture2;
uniform float g_Amount; // {"material":"strength","default":1}
varying vec4 v_Layer;

void main() {
    vec4 original = texSample2D(g_Texture2, v_Layer.xy);
    vec3 high = original.rgb - texSample2D(g_Texture0, v_Layer.xy).rgb;
#if GREYSCALE
    high = CAST3(dot(high, vec3(0.11, 0.59, 0.30)));
#endif
    vec3 boosted = original.rgb + g_Amount * high;
#if MASK
    boosted = mix(original.rgb, boosted, texSample2D(g_Texture1, v_Layer.zw).r);
#endif
    gl_FragColor = vec4(boosted, original.a);
}
