uniform vec4 g_RenderVar0;
varying vec2 v_Uv;

void main() {
    float radius = length(v_Uv - 0.5) * 2.0;
    float inner = 0.4999 * g_RenderVar0.y;
    float fade = saturate((radius - inner) / (1.0 - inner - inner));
    gl_FragColor = vec4(1.0, 0.0, 0.0, (1.0 - fade) * g_RenderVar0.x);
}
