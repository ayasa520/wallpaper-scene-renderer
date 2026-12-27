uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;

void main() {
    vec3 sum = texSample2D(g_Texture0, v_Uv).rgb;
    sum += texSample2D(g_Texture1, v_Uv).rgb;
    gl_FragColor = vec4(sum, 1.0);
}
