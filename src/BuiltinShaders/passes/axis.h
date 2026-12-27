attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec2 g_TexelSize;
varying vec2 v_Taps[13];

void main() {
    gl_Position = vec4(a_Position, 1.0);
    vec2 strideUV = g_TexelSize * VIVID_AXIS * 8.0;
    [unroll]
    for (int tap = 0; tap < 13; tap++) {
        v_Taps[tap] = a_TexCoord + strideUV * float(tap - 6);
    }
}
