uniform sampler2D g_Texture0;
varying vec3 v_Clip;

void main() {
    vec2 uv = 0.5 + vec2(0.5, -0.5) * (v_Clip.xy / v_Clip.z);
    vec3 target = texSample2D(g_Texture0, uv).rgb;
    float ink = step(dot(target, vec3(0.30, 0.59, 0.11)), 0.5);
    gl_FragColor = vec4(CAST3(ink), 1.0);
}
