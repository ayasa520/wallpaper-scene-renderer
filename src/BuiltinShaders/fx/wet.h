uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform vec4 g_Texture0Resolution;
uniform float g_Time;
varying vec4 v_Layer;

vec2 vividWaterWave(vec2 p, float phase) {
    vec3 horizontal = p.yyx * vec3(1.0, 2.30, 1.70) + phase * vec3(1.0, -1.37, 0.83);
    vec3 vertical = p.xxy * vec3(1.10, 2.70, 1.90) + phase * vec3(-0.91, 1.19, -1.53);
    float x = dot(sin(horizontal), vec3(0.50, 0.28, 0.22));
    float y = dot(sin(vertical), vec3(0.50, 0.26, 0.24));
    return vec2(x, y);
}

void main() {
    vec2 uv = v_Layer.xy;
    float aspect = g_Texture0Resolution.z / g_Texture0Resolution.w;
    vec2 p = uv * vec2(aspect, 1.0) * (6.2831853 * u_scale);
    vec2 reach = (u_strength * 0.04) / vec2(aspect, 1.0);
    vec2 band = max(reach * 2.0, CAST2(0.0001));
    vec2 fade = smoothstep(CAST2(0.0), band, uv) * smoothstep(CAST2(0.0), band, 1.0 - uv);
    vec2 shift = vividWaterWave(p, g_Time * u_animationSpeed) * reach * fade;
#if MASK
    shift *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    gl_FragColor = texSample2D(g_Texture0, uv + shift);
}
