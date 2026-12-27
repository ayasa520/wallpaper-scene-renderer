varying vec2 v_Corner[4];
uniform sampler2D g_Texture0;

void main() {
    vec4 sum = vec4(0.0, 0.0, 0.0, 0.0);
    float coverage = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec4 tap = texSample2D(g_Texture0, v_Corner[i]);
        coverage += tap.a;
        sum += tap.a * tap;
    }
    gl_FragColor = vec4(sum.rgb / max(coverage, 0.001), sum.a * 0.25);
}
