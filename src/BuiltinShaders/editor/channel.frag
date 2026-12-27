uniform vec4 g_Color4;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
varying vec4 v_Uvs;
varying float v_Mix;

void main() {
    vec4 layer = texSample2D(g_Texture0, v_Uvs.xy);
    float weight = saturate(v_Mix);
#if DOUBLEBUFFERED
    clip(v_Mix - 0.001);
    vec4 previous = texSample2D(g_Texture1, v_Uvs.zw);
    previous.rgb = mix(layer.rgb, previous.rgb, step(weight, previous.a));
    gl_FragColor = g_Color4 * mix(previous, layer, v_Mix);
#else
    gl_FragColor = layer * vec4(g_Color4.rgb * max(v_Mix, 1.0), weight);
#endif
}
