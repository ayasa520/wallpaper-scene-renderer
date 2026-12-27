uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;

void main() {
    vec4 dependency = texSample2D(g_Texture1, v_Uv);
    gl_FragColor = texSample2D(g_Texture0, v_Uv) * dependency;
}
