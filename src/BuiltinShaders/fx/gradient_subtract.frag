uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec2 v_Uv;
varying vec4 v_Horizontal;
varying vec4 v_Vertical;

float vividPressureChange(vec4 uv) {
    return texSample2D(g_Texture0, uv.zw).r - texSample2D(g_Texture0, uv.xy).r;
}

void main() {
    vec2 pressure = vec2(vividPressureChange(v_Horizontal), vividPressureChange(v_Vertical));
    vec2 flow = texSample2D(g_Texture1, v_Uv).xy;
    gl_FragColor = vec4(flow - pressure, 0.0, 1.0);
}
