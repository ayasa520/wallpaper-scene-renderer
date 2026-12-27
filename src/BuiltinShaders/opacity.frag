uniform float g_Alpha;
uniform sampler2D g_Texture0;
varying vec2 v_Uv;
void main() {
    vec4 sampled = texSample2D(g_Texture0, v_Uv);
    gl_FragColor = vec4(sampled.rgb, sampled.a * g_Alpha);
}
