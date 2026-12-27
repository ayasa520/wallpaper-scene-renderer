// Expand either mesh layout into a common set of endpoints and inward
// tangents. Width lives in the fourth component of each endpoint.
attribute vec4 a_PositionVec4;
attribute vec4 a_Color;
attribute vec4 a_TexCoordVec4;
attribute vec4 a_TexCoordVec4C1;
#if THICKFORMAT
attribute vec4 a_TexCoordVec4C2;
attribute vec4 a_TexCoordVec4C3;
#else
attribute vec3 a_TexCoordVec3C2;
uniform vec4 g_RenderVar0;
#endif

varying vec4 v_Finish;
varying vec3 v_InA;
varying vec3 v_InB;
varying vec2 v_Interval;
varying vec4 v_From;
varying vec4 v_To;

void main() {
    gl_Position = a_PositionVec4;
    v_From = a_Color;
    float count = a_TexCoordVec4.w;
    float index = a_TexCoordVec4C1.w;
    float lengthInCells = count - 1.0;
#if THICKFORMAT
    vec3 nextPosition = a_TexCoordVec4C2.xyz;
    v_Finish = vec4(a_TexCoordVec4.xyz, a_TexCoordVec4C2.w);
    v_To = a_TexCoordVec4C3;
    float origin = 1.0 - index / lengthInCells;
    float advance = -1.0 / lengthInCells;
#else
    vec3 nextPosition = a_TexCoordVec3C2;
    v_Finish = vec4(a_TexCoordVec4.xyz, a_PositionVec4.w);
    v_To = a_Color;
    // The first span of a history trail can be only partially populated.
    float partial = g_RenderVar0.z;
    if (count < g_RenderVar0.w) lengthInCells += partial;
    float origin = index < 0.5 ? 0.0 : (index - (1.0 - partial)) / lengthInCells;
    float advance = (index < 0.5 ? partial : 1.0) / lengthInCells;
#endif
    v_Interval = vec2(origin, origin + advance);
    vec3 chord = a_TexCoordVec4.xyz - a_PositionVec4.xyz;
    v_InA = (a_PositionVec4.xyz - a_TexCoordVec4C1.xyz) + chord;
    v_InB = (a_TexCoordVec4.xyz - nextPosition) - chord;
}
