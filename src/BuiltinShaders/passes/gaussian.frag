uniform sampler2D g_Texture0;
varying vec2 v_Taps[13];

void main() {
    static const float kernel[7] = {
        0.171834, 0.156756, 0.119007, 0.075189, 0.039533, 0.017298, 0.006299
    };
    vec3 rgb = CAST3(0.0);
    [unroll]
    for (int tap = 0; tap != 13; ++tap) {
        rgb += texSample2D(g_Texture0, v_Taps[tap]).rgb * kernel[abs(tap - 6)];
    }
    gl_FragColor = vec4(rgb, 1.0);
}
