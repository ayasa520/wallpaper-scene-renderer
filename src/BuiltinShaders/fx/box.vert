attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform vec4 g_Texture0Resolution;
varying vec2 v_Corner[4];

void main() {
    vec2 radius = 1.0 / g_Texture0Resolution.xy;
    for (int i = 0; i < 4; ++i) {
        vec2 side = vec2((i & 1) == 0 ? -1.0 : 1.0, i < 2 ? -1.0 : 1.0);
        v_Corner[i] = a_TexCoord + side * radius;
    }
    gl_Position = vec4(a_Position, 1.0);
}
