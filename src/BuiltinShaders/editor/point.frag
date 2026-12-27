uniform vec3 g_Color;
uniform float g_Alpha;
varying vec4 v_Tint;

void main() {
    gl_FragColor = v_Tint * vec4(g_Color, g_Alpha);
}
