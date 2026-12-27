uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
    uint width, height;
    g_Texture0.GetDimensions(width, height);
    vec2 strideUV = 3.333 / vec2(width, height);
    vec3 result = CAST3(0.0);
    [unroll]
    for (int i = 0; i < 9; ++i) {
        int2 tap = int2(i / 3, i % 3) - 1;
        int r = abs(tap.x) + abs(tap.y);
        float weight = r == 0 ? 48.0 : r == 1 ? 31.0 : 21.0;
        result += texSample2DLod(g_Texture0, v_Uv + tap * strideUV, 0.0).rgb * (weight / 256.0);
    }
    gl_FragColor = vec4(result, 1.0);
}
