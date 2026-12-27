uniform vec4 g_Texture0Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Filter;

void main() {
    vec2 stepUV = g_Scale / g_Texture0Resolution.zw;
#if VERTICAL
    v_Filter = vec4(a_TexCoord, 0.0, stepUV.y);
#else
    v_Filter = vec4(a_TexCoord, stepUV.x, 0.0);
#endif
    gl_Position = vec4(a_Position, 1.0);
}
