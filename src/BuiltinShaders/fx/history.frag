uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2; // {"combo":"MASK","mode":"opacitymask"}
uniform float g_Amount; // {"material":"rate","default":0.8}
varying vec4 v_Layer;

void main() {
    float weight = g_Amount;
#if MASK
    float mask = texSample2D(g_Texture2, v_Layer.zw).r;
    weight += (1.0 - g_Amount) * (1.0 - mask);
#endif
    gl_FragColor = mix(texSample2D(g_Texture1, v_Layer.xy),
                       texSample2D(g_Texture0, v_Layer.xy), weight);
}
