attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform vec4 g_Texture2Resolution;
varying vec4 v_Layer;

void main() {
    vec2 mask = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
    v_Layer = vec4(a_TexCoord, mask);
    gl_Position = vec4(a_Position, 1.0);
}
