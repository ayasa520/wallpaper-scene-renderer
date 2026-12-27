uniform mat4 g_ModelViewProjectionMatrix;
#if VIVID_LEGACY_EFFECTS
uniform vec4 g_Texture2Resolution;
#else
uniform vec4 g_Texture1Resolution;
#endif
attribute vec2 a_TexCoord;
attribute vec3 a_Position;

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
#if VIVID_LEGACY_EFFECTS
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy);
#else
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
#endif
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(vividQuad()));
#else
    v_Water = vividWaterUV(a_TexCoord);
#endif
}
