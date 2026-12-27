uniform sampler2D g_Texture0; // {"material":"framebuffer"}
varying vec2 v_Uv;

void main() {
    gl_FragColor = texSample2D(g_Texture0, v_Uv);
}
