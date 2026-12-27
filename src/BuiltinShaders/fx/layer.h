uniform mat4 g_ModelViewProjectionMatrix;
#if VIVID_LEGACY_EFFECTS
uniform vec4 g_Texture2Resolution;
#else
uniform vec4 g_Texture1Resolution;
#endif
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec4 v_Layer;

vec4 vividLayerVertex() {
#if VIVID_LEGACY_EFFECTS
    vec2 padded = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#else
    vec2 padded = a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy;
#endif
    v_Layer = vec4(a_TexCoord, padded);
    return mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
