uniform float g_Alpha;
varying vec3 v_Normal;

void main() {
    float diffuse = dot(normalize(v_Normal), normalize(CAST3(0.707)));
    float shade = pow(0.5 * diffuse + 0.5, 0.7);
    gl_FragColor = vec4(CAST3(shade), g_Alpha);
}
