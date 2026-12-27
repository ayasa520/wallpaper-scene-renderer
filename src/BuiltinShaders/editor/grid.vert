attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelMatrix;
varying vec4 v_Bounds;
varying vec2 v_Grid;

void main() {
    gl_Position = vec4(a_Position, 1.0);
    vec4 image = g_ModelMatrix[1];
    v_Grid = mix(image.xw, image.zy, a_TexCoord);
    v_Bounds = g_ModelMatrix[0];
}
