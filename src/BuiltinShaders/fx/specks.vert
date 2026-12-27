attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec4 g_Texture0Resolution;
varying vec2 v_Seed;

void main() {
    v_Seed = a_TexCoord * 5.0;
    gl_Position = vec4(a_Position, 1.0);
}
