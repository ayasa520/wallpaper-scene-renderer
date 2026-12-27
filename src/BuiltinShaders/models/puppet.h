#ifndef VIVID_PUPPET_INCLUDED
#define VIVID_PUPPET_INCLUDED
#include "vivid_skin.h"
#include "base/morph_vertex_v1.h"
attribute vec2 a_TexCoord;
#if SPRITESHEET
uniform vec4 g_Texture0Rotation;
uniform vec2 g_Texture0Translation;
#endif
#if PUPPET_VIRTUAL_DEPTH
attribute vec2 a_PuppetShadowData;
#if SKINNING
uniform float g_BonesShadowHeight[BONECOUNT];
uniform float g_PuppetShadowHeightScale;
#endif
#endif

#if MORPHING
attribute vec4 a_PositionVec4;
#if !(HLSL && SHADERVERSION >= 70)
uniform sampler2D g_Texture5; // {"hidden":true,"material":"morph"}
uniform vec4 g_Texture5Resolution;
#endif

#if MORPHING_MODIFIERS
#if SHADERVERSION < 70
#define VIVID_MODIFIER_COUNT 11
#else
#define VIVID_MODIFIER_COUNT 16
#endif
uniform mat4x3 g_MorphBoneTransform[VIVID_MODIFIER_COUNT];
uniform vec3 g_MorphBoneRules[VIVID_MODIFIER_COUNT];

float vividMorphMask(uint target, vec3 p) {
#if SKINNING
    p = mul(vec4(p, 1.0), vividPose());
#endif
    vec3 rule = g_MorphBoneRules[target];
    vec3 d = mul(vec4(p, 1.0), g_MorphBoneTransform[target]);
    vec2 extent = vec2(length(d.xy), d.x);
    vec2 mask = smoothstep(rule.y, rule.z, extent);
    return mix(mask.x, mask.y, rule.x);
}
#endif

vec4 vividPuppetDelta(uint id) {
#if HLSL && SHADERVERSION >= 70
    return LoadMorphBuffer8(id);
#else
    vec2 stepUV = 1.0 / g_Texture5Resolution.xy;
    uint2 cell = uint2(id % uint(g_Texture5Resolution.x), id / uint(g_Texture5Resolution.y));
    vec2 uv = vec2(cell) * stepUV + 0.5 * stepUV;
    return texSample2DLod(g_Texture5, uv, 0.0);
#endif
}

vec3 vividPuppetOrigin() { return a_PositionVec4.xyz; }
#else
attribute vec3 a_Position;
vec3 vividPuppetOrigin() { return a_Position; }
#endif

vec3 vividPuppetPose(vec3 base, out float opacity) {
    opacity = 1.0;
#if MORPHING
    vec3 offset = CAST3(0.0);
    uint count = a_PositionVec4.w > 0.0 ? MORPH_TARGET_COUNT(g_MorphOffsets) : 0u;
    for (uint i = 0u; i < count; ++i) {
        uint slot = MORPH_TARGET_INDEX(i);
        vec4 delta = vividPuppetDelta(uint(a_PositionVec4.w) + g_MorphOffsets[slot]);
        float amount = g_MorphWeights[slot];
#if MORPHING_MODIFIERS
        amount *= vividMorphMask(i, base);
#endif
        offset += delta.xyz * amount;
#if !PRELIGHTING
        opacity *= delta.w * amount + (1.0 - amount);
#endif
    }
    base += offset * MORPH_POSITION_SCALE(g_MorphWeights);
#endif
#if SKINNING
    base = mul(vec4(base, 1.0), vividPose());
#if SKINNING_ALPHA
    opacity *= vividOpacity();
#endif
#endif
    return base;
}

vec3 vividPuppetShadow(vec3 local) {
#if PUPPET_VIRTUAL_DEPTH && SKINNING
    uint bone = uint(a_PuppetShadowData.x);
    local.z += (g_BonesShadowHeight[bone] + a_PuppetShadowData.y) * g_PuppetShadowHeightScale;
#endif
    return local;
}

vec2 vividPuppetUv(vec2 uv) {
#if SPRITESHEET
    return g_Texture0Translation + uv.x * g_Texture0Rotation.xy + uv.y * g_Texture0Rotation.zw;
#else
    return uv;
#endif
}
#endif
