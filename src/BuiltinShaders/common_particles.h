#ifndef VIVID_PARTICLE_OPERATIONS
#define VIVID_PARTICLE_OPERATIONS
#include "vivid_particle.h"

uniform vec3 g_OrientationRight;
uniform vec3 g_OrientationUp;
uniform vec3 g_OrientationForward;
uniform vec3 g_EyePosition;
uniform mat4 g_ModelMatrixInverse;
uniform vec4 g_RenderVar0;
uniform vec4 g_RenderVar1;
uniform vec4 g_Texture0Resolution;

void ComputeParticleTangents(vec3 angles, out vec3 u, out vec3 v) {
    mat3 basis = mat3(g_OrientationRight, g_OrientationUp, g_OrientationForward);
    vividParticleAxes(angles, u, v);
    u = mul(u, basis);
    v = mul(v, basis);
}

void ComputeParticleTrailTangents(vec3 center, vec3 motion, out vec3 u, out vec3 v) {
    vec3 eye = mul(vec4(g_EyePosition, 1.0), g_ModelMatrixInverse).xyz;
    vividTrailAxes(center, motion, eye, g_RenderVar0.xyz, u, v);
}

vec3 ComputeParticlePosition(vec2 uv, float aspect, vec4 quad, vec3 u, vec3 v) {
    vec3 dx = (u * quad.w) * (uv.x - 0.5);
    vec3 dy = (v * quad.w) * (0.5 - uv.y);
    return quad.xyz + (dx + dy * aspect);
}

void ComputeSpriteFrame(float phase, out vec4 origins, out vec2 extent, out float blend) {
    float width = 1.0;
#if SPRITESHEETBLENDNPOT
    width = g_Texture0Resolution.z / g_Texture0Resolution.x;
#endif
    extent = g_RenderVar1.xy;
    vividSheetCells(phase, g_RenderVar1.xyz, width, origins, blend);
}

uniform mat4 g_ModelViewProjectionMatrix;
#if DEPTHOFFSET
uniform vec3 g_ViewForward;
uniform mat4 g_ViewProjectionMatrix;
uniform float g_DepthOffset; // {"material":"ui_editor_properties_depth_offset_distance","default":1}
#endif

vec4 ComputeParticleProjectedPositionInternal(vec3 local, out vec4 fadeClip) {
    vec4 clip = mul(vec4(local, 1.0), g_ModelViewProjectionMatrix);
    fadeClip = clip;
#if DEPTHOFFSET
    // Move the test depth along the view ray without resizing the quad.
    vec4 offset = vec4(g_DepthOffset * g_ViewForward, 0.0);
    fadeClip -= mul(offset, g_ViewProjectionMatrix);
    clip.z = (fadeClip.z / max(fadeClip.w, 0.0001)) * clip.w;
#endif
    return clip;
}

vec4 ComputeParticleProjectedPosition(vec3 local) {
    vec4 unused;
    return ComputeParticleProjectedPositionInternal(local, unused);
}

#if GS_ENABLED
uniform vec4 g_ParticleNearFadePlane;
vec4 ComputeParticleProjectedPosition(vec3 local, out float fade) {
    vec4 test;
    vec4 clip = ComputeParticleProjectedPositionInternal(local, test);
    fade = dot(g_ParticleNearFadePlane, test);
    return clip;
}
#endif

uniform vec3 g_ViewRight;
uniform vec3 g_ViewUp;
#if REFRACT
uniform float g_RefractAmount; // {"material":"ui_editor_properties_refract_amount","default":0.05}
#endif

void ComputeScreenRefractionCoord(vec4 clip, out vec4 screen) {
    screen = clip;
#ifdef HLSL
    screen.y *= -1.0;
#endif
}

void ComputeScreenRefractionTangents(vec4 clip, vec3 u, vec3 v, out vec4 screen, out vec4 axes) {
    ComputeScreenRefractionCoord(clip, screen);
    axes = vividViewAxes(u, v, g_ViewRight, g_ViewUp);
#if REFRACT
    axes *= g_RefractAmount;
#endif
}
#endif
