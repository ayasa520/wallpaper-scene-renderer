uniform vec3 g_Color;
uniform float g_Alpha;
uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
    gl_FragColor = vec4(g_Color, g_Alpha) * texSample2D(g_Texture0, v_Uv);
}
