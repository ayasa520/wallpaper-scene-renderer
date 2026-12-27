uniform float g_Alpha;
uniform vec3 g_Color;
#ifdef VERTEXCOLOR
varying vec4 v_Color;
#endif
void main() {
    gl_FragColor = vec4(g_Color, g_Alpha);
#ifdef VERTEXCOLOR
    gl_FragColor *= v_Color;
#endif
}
