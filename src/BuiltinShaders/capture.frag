uniform sampler2D g_Texture0;
varying vec4 v_Clip;
void main() {
    vec2 uv = (v_Clip.xy / v_Clip.w) * vec2(0.5, -0.5) + vec2(0.5, 0.5);
    vec4 pixel = texSample2D(g_Texture0, uv);
#if CLEARALPHA == 1
    pixel.a = 0.0;
#endif
    gl_FragColor = pixel;
}
