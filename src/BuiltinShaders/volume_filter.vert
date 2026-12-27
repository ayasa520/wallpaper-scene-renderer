uniform vec4 g_Texture0Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
varying vec2 v_Pixel;

void main() {
    v_Pixel = 1.0 / g_Texture0Resolution.xy;
    v_Uv = a_TexCoord;
    gl_Position = vec4(a_Position, 1.0);
}
