uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
uniform vec4 g_Texture2Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
#if MASK
varying vec2 v_Mask;
#endif

vec4 vividDepthVertex() {
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
#if MASK
    v_Mask = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
    return mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
