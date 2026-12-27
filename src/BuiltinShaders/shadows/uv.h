// [COMBO] {"combo":"UVSCROLLING"}
#if NATIVEBLENDPREP == 2
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#if UVSCROLLING
uniform float g_Time;
uniform vec2 u_UVScrollSpeed; // {"material":"uvscrollspeed"}
#endif

vec2 vividCasterUV() {
#if UVSCROLLING
    return a_TexCoord + g_Time * u_UVScrollSpeed;
#else
    return a_TexCoord;
#endif
}
#endif
