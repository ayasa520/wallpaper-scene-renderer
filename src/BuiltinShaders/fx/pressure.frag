uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;
varying vec4 v_Horizontal;
varying vec4 v_Vertical;

float vividPressure(vec2 uv) {
    return texSample2D(g_Texture1, uv).r;
}

void main() {
    float sum = vividPressure(v_Horizontal.xy) + vividPressure(v_Horizontal.zw);
    sum += vividPressure(v_Vertical.xy);
    sum += vividPressure(v_Vertical.zw);
    float divergence = texSample2D(g_Texture0, v_Uv).r;
    gl_FragColor = vec4((sum - divergence) * 0.25, 0.0, 0.0, 1.0);
}
