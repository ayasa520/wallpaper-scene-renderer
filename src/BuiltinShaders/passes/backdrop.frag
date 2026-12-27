uniform float g_Alpha;
varying vec2 v_Uv;

void main() {
    vec2 halfSize = 0.5 / fwidth(v_Uv);
    float corner = halfSize.y * 0.25;
    vec2 delta = halfSize * abs(2.0 * v_Uv - 1.0) - halfSize + corner;
    float outside = length(max(delta, 0.0));
    float inside = min(0.0, max(delta.x, delta.y));
    float coverage = saturate(0.5 - (outside + inside - corner));
    gl_FragColor = vec4(0.0, 0.0, 0.0, g_Alpha * coverage);
}
