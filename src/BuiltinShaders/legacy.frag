uniform float g_Brightness; // {"material":"Brightness","default":1}
uniform float g_UserAlpha; // {"material":"Alpha","default":1}
uniform sampler2D g_Texture0;
varying vec2 v_Uv;
#if SKINNING_ALPHA
varying float v_Opacity;
#endif
void main() {
    vec4 sampled = texSample2D(g_Texture0, v_Uv);
    gl_FragColor = sampled * vec4(g_Brightness, g_Brightness, g_Brightness, g_UserAlpha);
#if SKINNING_ALPHA
    gl_FragColor.a *= v_Opacity;
#endif
}
