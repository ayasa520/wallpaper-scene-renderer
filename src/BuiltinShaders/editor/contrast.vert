uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
varying vec3 v_Clip;

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Clip = gl_Position.xyw;
}
