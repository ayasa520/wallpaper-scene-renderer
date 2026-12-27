// [COMBO] {"combo":"KERNEL","default":0}
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec4 v_Filter;
#if MASK
uniform vec4 g_Texture2Resolution;
varying vec2 v_Mask;
#endif

void main() {
    vec2 strideUV = g_Scale / g_Texture0Resolution.zw;
    vec4 p = vec4(a_Position, 1.0);
#if VERTICAL
    p = mul(p, g_ModelViewProjectionMatrix);
    strideUV.x = 0.0;
#else
    strideUV.y = 0.0;
#endif
    gl_Position = p;
    v_Filter = vec4(a_TexCoord, strideUV);
#if MASK
    v_Mask = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
}
