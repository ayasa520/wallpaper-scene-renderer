uniform sampler2D g_Texture0;
varying vec2 v_Uv;
#if UNPREMULTIPLY
uniform vec4 g_Color4;
#endif

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Uv);
#if UNPREMULTIPLY
    pixel.rgb /= max(1e-6, pixel.a);
    pixel.a *= g_Color4.a;
#endif
    gl_FragColor = pixel;
}
