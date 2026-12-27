// [COMBO] {"combo":"KERNEL","default":0}
#if VIVID_PRECISE_OUTPUT && VERTICAL
uniform mat4 g_ModelViewProjectionMatrix;
#endif
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform vec4 g_Texture0Resolution;
#if KERNEL == 2
varying vec2 v_Taps[3];
#define VIVID_RADIUS 1
#elif KERNEL == 1
varying vec2 v_Taps[7];
#define VIVID_RADIUS 3
#else
varying vec2 v_Taps[13];
#define VIVID_RADIUS 6
#endif

void main() {
#if VIVID_PRECISE_OUTPUT && VERTICAL
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
#else
    gl_Position = vec4(a_Position, 1.0);
#endif
#if VERTICAL
    vec2 delta = vec2(0.0, g_Scale.y / g_Texture0Resolution.w);
#else
    vec2 delta = vec2(g_Scale.x / g_Texture0Resolution.z, 0.0);
#endif
    for (int tap = -VIVID_RADIUS; tap <= VIVID_RADIUS; ++tap)
        v_Taps[tap + VIVID_RADIUS] = a_TexCoord + delta * float(tap);
}
