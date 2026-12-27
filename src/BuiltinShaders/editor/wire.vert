uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec4 a_Color;
varying vec4 v_Line;

void main() {
    v_Line = a_Color;
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
