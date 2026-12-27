uniform float g_Brightness; // {"material":"Bright","default":1}
uniform float g_Power; // {"material":"Power","default":1}
uniform float g_UserAlpha; // {"material":"Alpha","default":1}
uniform sampler2D g_Texture0;
varying vec2 v_Uv;
#if MULTI
uniform sampler2D g_Texture1;
varying vec2 v_Overlay;
#endif

void main() {
    vec4 color = texSample2D(g_Texture0, v_Uv);
#if MULTI
    color *= texSample2D(g_Texture1, v_Overlay);
#endif
    vec3 corrected = pow(color.rgb * g_Brightness, vec3(g_Power, g_Power, g_Power));
    gl_FragColor = vec4(corrected, color.a * g_UserAlpha);
}
