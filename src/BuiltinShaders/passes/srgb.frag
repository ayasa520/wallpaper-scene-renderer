uniform sampler2D g_Texture0;
uniform vec2 g_HDRParams;
varying vec2 v_Uv;

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Uv);
    vec3 exposed = pixel.rgb / g_HDRParams.x;
    vec3 encoded = 1.055 * pow(exposed, CAST3(1.0 / 2.4)) - 0.055;
    gl_FragColor = vec4(max(0.0, encoded), pixel.a);
}
