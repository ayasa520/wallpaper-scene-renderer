attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform float g_DetectionSize; // {"material":"size","default":1}
varying vec2 v_Taps[9];

void main() {
    vec2 grid = (1.0 / g_Texture0Resolution.zw) * g_DetectionSize;
    for (int i = 0; i < 9; ++i) {
        vec2 stepUV = vec2(float(i % 3 - 1), float(i / 3 - 1));
        v_Taps[i] = a_TexCoord + grid * stepUV;
    }
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
