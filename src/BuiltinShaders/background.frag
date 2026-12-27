uniform sampler2D g_Texture1;
uniform sampler2D g_Texture0;
varying vec2 v_Local;
varying vec3 v_Frame;

void main() {
    vec2 backgroundUV = (v_Frame.xy / v_Frame.z) * 0.5 + vec2(0.5, 0.5);
    vec3 background = texSample2D(g_Texture1, backgroundUV).rgb;
    vec4 layer = texSample2D(g_Texture0, v_Local);
    gl_FragColor = vec4(mix(background, layer.rgb, layer.a), 1.0);
}
