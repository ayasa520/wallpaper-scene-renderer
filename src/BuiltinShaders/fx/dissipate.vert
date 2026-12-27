uniform float u_Pressure; // {"material":"pressure","default":0.8}
uniform float g_Frametime;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec3 v_Decay;

void main() {
    v_Decay = vec3(a_TexCoord, pow(u_Pressure, g_Frametime * 60.0));
    gl_Position = vec4(a_Position, 1.0);
}
