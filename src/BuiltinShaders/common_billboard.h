#ifndef VIVID_BILLBOARD_INCLUDED
#define VIVID_BILLBOARD_INCLUDED

#if SPRITE && !BILLBOARD_SHADOW_PASS
#include "common_vertex.h"
uniform vec3 g_LightAmbientColor;
uniform vec3 g_LightSkylightColor;
#else
#include "base/model_vertex_v1.h"
uniform vec4 g_RenderVar1;
#endif

uniform mat4 g_AltModelMatrix;
uniform vec4 g_RenderVar0;

vec3 NormalizeBillboardDirection(vec3 v) {
    return v / sqrt(max(1e-12, dot(v, v)));
}

#if BILLBOARD_SHADOW_PASS
// A perspective shadow projects from a single point. Solve the three
// homogeneous equations for its ray, leaving the overall scale out since
// only the direction is needed. A parallel projection uses the depth axis.
vec3 CalculateBillboardShadowDirection(vec3 pivot, mat4 projection) {
    vec4 x = mul(vec4(1.0, 0.0, 0.0, 0.0), projection);
    vec4 y = mul(vec4(0.0, 1.0, 0.0, 0.0), projection);
    vec4 z = mul(vec4(0.0, 0.0, 1.0, 0.0), projection);
    vec3 w = vec3(x.w, y.w, z.w);
    vec3 ray;
    if (dot(w, w) == 0.0) {
        ray = vec3(x.z, y.z, z.z);
#if REVERSEDEPTH
        ray = -ray;
#endif
    } else {
        vec3 u = vec3(x.x, y.x, z.x);
        vec3 v = vec3(x.y, y.y, z.y);
        vec3 rhs = mul(vec4(pivot, 1.0), projection).xyw;
        vec3 a = cross(v, w);
        ray = rhs.x * a + rhs.y * cross(w, u) + rhs.z * cross(u, v);
        if (dot(u, a) < 0.0) ray = -ray;
    }
    float squared = dot(ray, ray);
    return squared > 0.0 ? ray / sqrt(squared) : vec3(0.0, 0.0, -1.0);
}
#else
uniform vec3 g_EyePosition;
uniform vec3 g_ViewForward;
uniform vec3 g_ViewRight;
uniform vec3 g_ViewUp;
#endif

#if !SPRITE || BILLBOARD_SHADOW_PASS
vec3 vividMountedAxis(vec3 axis, uint joint) {
#if SKINNING
    axis = mul(vec4(axis, 0.0), g_Bones[joint]);
#endif
    return mul(vec4(axis, 0.0), g_ModelMatrix).xyz;
}

vec3 vividSecondaryAxis(vec3 primary) {
    return abs(primary.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
}

vec3 vividFaceAround(vec3 axis, vec3 aim) {
    float minimum = max(1e-12, dot(aim, aim) * 1e-12);
    vec3 flat = aim - axis * dot(aim, axis);
    if (dot(flat, flat) < minimum) {
        vec3 secondary = vividSecondaryAxis(axis);
        flat = secondary - axis * dot(secondary, axis);
    }
    return NormalizeBillboardDirection(flat);
}

vec4 ApplyBillboardPosition(vec3 corner, uint joint,
#if BILLBOARD_SHADOW_PASS
                            mat4 projection,
#endif
                            out mat3 basis, out vec3 extent) {
    vec4 pivot = mul(vec4(0.0, 0.0, 0.0, 1.0), g_AltModelMatrix);
#if SKINNING
    pivot.xyz = mul(pivot, g_Bones[joint]);
#endif
    vec3 center = mul(pivot, g_ModelMatrix).xyz;
    vec3 x = vividMountedAxis(mul(vec4(1.0, 0.0, 0.0, 0.0), g_AltModelMatrix).xyz, joint);
    vec3 y = vividMountedAxis(mul(vec4(0.0, 1.0, 0.0, 0.0), g_AltModelMatrix).xyz, joint);
    vec3 z = vividMountedAxis(mul(vec4(0.0, 0.0, 1.0, 0.0), g_AltModelMatrix).xyz, joint);
    extent = vec3(length(x), length(y), length(z));
    bool mirrored = dot(cross(x, y), z) < 0.0;

#if BILLBOARD_SHADOW_PASS
    vec3 sight = CalculateBillboardShadowDirection(center, projection);
#else
    vec3 sight = center - g_EyePosition;
#endif
    vec3 u, v, n;
    if (g_RenderVar0.y > 0.5) {
        v = vividMountedAxis(g_RenderVar1.xyz, joint);
        if (dot(v, v) < 1e-12) v = vec3(0.0, 1.0, 0.0);
        v = NormalizeBillboardDirection(v);
        n = vividFaceAround(v, sight);
        u = NormalizeBillboardDirection(cross(n, v));
    } else {
#if BILLBOARD_SHADOW_PASS
        n = sight;
        u = NormalizeBillboardDirection(cross(n, vividSecondaryAxis(n)));
        v = NormalizeBillboardDirection(cross(u, n));
#else
        u = NormalizeBillboardDirection(g_ViewRight);
        v = NormalizeBillboardDirection(g_ViewUp);
        n = NormalizeBillboardDirection(g_ViewForward);
#endif
    }
    if (mirrored) u = -u;
    basis = mat3(u, v, n);
    return vec4(center + mul(corner * extent, basis), 1.0);
}
#endif
#endif
