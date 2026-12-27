attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform float g_ScrollX; // {"material":"speedx","default":0.2}
uniform float g_ScrollY; // {"material":"speedy","default":0.2}
uniform float g_Time;
varying vec4 v_Scroll;

void main() {
    vec2 velocity = vec2(g_ScrollX, g_ScrollY);
#if VIVID_LEGACY_EFFECTS
    vec2 rate = sign(velocity) * pow(velocity, CAST2(2.0));
#else
    vec2 rate = velocity * abs(velocity);
#endif
    v_Scroll = vec4(a_TexCoord, rate * g_Time);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
