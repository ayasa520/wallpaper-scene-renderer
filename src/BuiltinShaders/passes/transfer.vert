attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#ifdef TRANSFORM
uniform mat4 g_ModelViewProjectionMatrix;
#endif
#if SPRITESHEET
uniform vec4 g_Texture0Rotation;
uniform vec2 g_Texture0Translation;
#endif

void main() {
    vec4 p = vec4(a_Position, 1.0);
#ifdef TRANSFORM
    p = mul(p, g_ModelViewProjectionMatrix);
#endif
    gl_Position = p;
    v_Uv = a_TexCoord;
#if SPRITESHEET
    v_Uv = g_Texture0Translation + a_TexCoord.x * g_Texture0Rotation.xy
                                + a_TexCoord.y * g_Texture0Rotation.zw;
#endif
}
