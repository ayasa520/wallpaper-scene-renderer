uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#if COPYBG
uniform mat4 g_EffectModelViewProjectionMatrix;
varying vec3 v_Background;
#endif

void main() {
    vec4 p = vec4(a_Position, 1.0);
    gl_Position = mul(p, g_ModelViewProjectionMatrix);
    v_Uv = a_TexCoord;
#if COPYBG
    vec4 clipSpace = mul(p, g_EffectModelViewProjectionMatrix);
    v_Background = vec3(clipSpace.x, -clipSpace.y, clipSpace.w);
#endif
}
