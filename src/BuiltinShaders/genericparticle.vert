attribute vec3 a_Position;
attribute vec4 a_Color;
attribute vec4 a_TexCoordVec4;

varying vec4 v_SpinSize;
varying vec4 v_InstanceTint;

#if TRAILRENDERER || SPRITESHEET
attribute vec4 a_TexCoordVec4C1;
#endif
#if TRAILRENDERER
varying vec3 v_Motion;
#endif
#if SPRITESHEET
varying float v_Phase;
#endif

void main() {
    v_SpinSize = a_TexCoordVec4;
    v_InstanceTint = a_Color;
    gl_Position = vec4(a_Position, 1.0);
#if TRAILRENDERER
    v_Motion = a_TexCoordVec4C1.xyz;
#endif
#if SPRITESHEET
    v_Phase = frac(a_TexCoordVec4C1.w);
#endif
}
