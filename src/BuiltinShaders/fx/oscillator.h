attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture1Resolution;
uniform float g_Time;
uniform float g_Phase; // {"material":"phase","default":0}
varying vec4 v_Motion;
#if MASK
varying vec2 v_Mask;
#endif

vec4 vividOscillate(vec2 dimensions) {
    float angle = g_Time * g_Speed;
    angle += g_Phase * 6.28318530718;
    v_Motion = vec4(a_TexCoord, dimensions.x / dimensions.y, sin(angle) * g_Amount);
#if MASK
    v_Mask = a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy;
#endif
    return mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
