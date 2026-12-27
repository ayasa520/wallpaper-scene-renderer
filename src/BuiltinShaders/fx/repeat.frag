// [COMBO] {"combo":"REPEAT","default":1}
uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
#if REPEAT
    gl_FragColor = texSample2D(g_Texture0, frac(v_Uv));
#else
    gl_FragColor = texSample2D(g_Texture0, v_Uv);
#endif
}
