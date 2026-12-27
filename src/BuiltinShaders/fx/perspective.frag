// [COMBO] {"combo":"REPEAT","default":0}
uniform sampler2D g_Texture0;
varying vec3 v_Mapped;

void main() {
    vec2 uv = v_Mapped.xy / v_Mapped.z;
    float coverage = step(0.0, v_Mapped.z);
#if REPEAT
    uv = frac(uv);
#else
    vec2 inside = step(abs(uv - 0.5), CAST2(0.5));
    coverage *= inside.x * inside.y;
#endif
    vec4 pixel = texSample2D(g_Texture0, uv);
    gl_FragColor = vec4(pixel.rgb, pixel.a * coverage);
}
