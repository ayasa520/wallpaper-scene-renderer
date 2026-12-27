varying vec4 v_Layer;
uniform float g_UserAlpha; // {"material":"alpha","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    float coverage = g_UserAlpha;
#if MASK
    coverage *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    gl_FragColor = vec4(pixel.rgb, pixel.a * coverage);
}
