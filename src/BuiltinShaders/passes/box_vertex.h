attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Box;
varying vec2 v_Uv;

void main() {
    v_Uv = a_TexCoord;
    v_Box = vec4(v_Uv - VIVID_BOX_RADIUS, v_Uv + VIVID_BOX_RADIUS);
    gl_Position = vec4(a_Position, 1.0);
}
