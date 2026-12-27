#include "quick/prism.h"
uniform mat4 g_ModelViewProjectionMatrixInverse;
uniform float u_FogFarHeight; // {"default":5,"material":"fogfarheight","hidden":true}
uniform float u_FogMaxHeight; // {"default":50,"material":"fogmaxheight"}
attribute vec3 a_Position;
attribute vec3 a_Normal;
attribute vec4 a_Tangent4;
attribute vec4 a_TexCoordVec4;
attribute vec4 a_Color4u;

void main() {
    vec3 u = a_Normal;
    vec3 v = a_Tangent4.xyz;
    float face = step(3.0, a_TexCoordVec4.z);
    float id = a_TexCoordVec4.z - 3.0 * face;
    vec2 b = vec2(1.0 - abs(id - 1.0), step(1.5, id));
    vec2 anchor = face > 0.0 ? b : vec2(b.y, 1.0 - b.x - b.y);
    vec2 d = anchor - b;

    vec2 bounds = max(0.0, vec2(u_FogFarHeight, u_FogMaxHeight));
    float slope = (bounds.y - bounds.x) * a_Tangent4.w;
    float top = mix(bounds.x, bounds.y, a_TexCoordVec4.w);
    float sampleTop = top + dot(d, vec2(u.z, v.z)) * slope;
    float cloud = saturate(vividFogMap(a_Color4u.xyz));
    float margin = 0.25 * sampleTop * cloud * cloud;
    float h = mix(-u_FogRelief * top, top + margin, face);
    vec3 local = a_Position + vec3(0.0, h, 0.0);

    vec4 eye = mul(vec4(0.0, 0.0, 1.0, 0.0), g_ModelViewProjectionMatrixInverse);
    vec3 fromFloor = eye.xyz / eye.w - a_Position;
    vec2 shift = vividSolve(fromFloor.zx, u.zx, v.zx, vividDet(u.zx, v.zx));
    float floorDelta = dot(shift, vec2(u.y, v.y));
    v_Observer = vec4(b + shift, fromFloor.y - floorDelta, top + fromFloor.z * slope);
    v_Back = vec4(b, h, top);
    v_Anchor = vec3(anchor, margin);
    v_Path = vec3(0.0, h, 0.0) - fromFloor;
    v_Surface = a_Color4u;

    vec3 base = a_Position + d.x * u + d.y * v;
    vec4 photo = mul(vec4(base, 1.0), g_ModelViewProjectionMatrix);
    v_Photo = vec4(photo.xy / photo.w, a_TexCoordVec4.xy);
    gl_Position = mul(vec4(local, 1.0), g_ModelViewProjectionMatrix);
    v_Project = vividProjectFog(gl_Position);
}
