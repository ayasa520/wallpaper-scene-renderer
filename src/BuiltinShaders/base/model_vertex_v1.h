#ifndef VIVID_MODEL_VERTEX_INCLUDED
#define VIVID_MODEL_VERTEX_INCLUDED
#include "common_vertex.h"
#include "vivid_morph.h"
#include "vivid_skin.h"

uniform mat4 g_ModelMatrix;
uniform mat3 g_NormalModelMatrix;
uniform vec3 g_LightAmbientColor;
uniform vec3 g_LightSkylightColor;
#if NORMALMAP
attribute vec4 a_Tangent4;
#endif

void ApplyPosition(vec3 local, out vec4 world) {
    world = mul(vec4(local, 1.0), g_ModelMatrix);
}

void ApplyPositionNormal(vec3 local, vec3 normal, out vec4 world, out vec3 direction) {
    ApplyPosition(local, world);
    direction = mul(normal, g_NormalModelMatrix);
}

void ApplySkinningPosition(vec3 local, uvec4 joints, vec4 weights, out vec4 world) {
#if SKINNING
    local = mul(vec4(local, 1.0), vividWeightedPose(joints, weights));
#endif
    ApplyPosition(local, world);
}

void ApplySkinningPositionNormal(vec3 local, inout vec3 normal, uvec4 joints, vec4 weights,
                                 out vec4 world, out vec3 direction) {
#if SKINNING
    mat4x3 transform = vividWeightedPose(joints, weights);
    local = mul(vec4(local, 1.0), transform);
    normal = mul(normal, CAST3X3(transform));
#endif
    ApplyPositionNormal(local, normal, world, direction);
}

void ApplyTangentSpace(vec3 normal, vec4 tangent, out vec3 u, out vec3 v) {
    BuildTangentSpace(g_NormalModelMatrix, normal, tangent, u, v);
}

void ApplySkinningTangentSpace(vec3 normal, vec4 tangent, uvec4 joints, vec4 weights,
                               out vec3 u, out vec3 v) {
#if SKINNING
    tangent.xyz = mul(tangent.xyz, CAST3X3(vividWeightedPose(joints, weights)));
#endif
    ApplyTangentSpace(normal, tangent, u, v);
}

vec3 ApplyAmbientLighting(vec3 normal) {
    return mix(g_LightSkylightColor, g_LightAmbientColor, 0.5 * normal.y + 0.5);
}

void ClipSpaceToScreenSpace(vec4 clip, out vec3 screen) {
    screen = clip.xyw;
#ifdef HLSL
    screen.y *= -1.0;
#endif
}
#endif
