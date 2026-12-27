uniform sampler2DBackBuffer g_Texture0;
uniform vec4 g_Texture0Resolution;
varying vec2 v_Uv;

void main() {
    float z = texSample2DBackBuffer(g_Texture0, v_Uv, g_Texture0Resolution.xy).x;
    gl_FragColor = vec4(z, 0.0, 0.0, 1.0);
}
