#ifndef VIVID_SKIN_INCLUDED
#define VIVID_SKIN_INCLUDED

#if SKINNING
attribute uvec4 a_BlendIndices;
attribute vec4 a_BlendWeights;
uniform mat4x3 g_Bones[BONECOUNT];

mat4x3 vividWeightedPose(uvec4 indices, vec4 weights) {
    mat4x3 pose = g_Bones[indices.x] * weights.x;
    [unroll]
    for (int influence = 1; influence < 4; ++influence) {
        pose += g_Bones[indices[influence]] * weights[influence];
    }
    return pose;
}

mat4x3 vividPose() {
    return vividWeightedPose(a_BlendIndices, a_BlendWeights);
}
#endif

#if SKINNING && SKINNING_ALPHA
uniform float g_BonesAlpha[BONECOUNT];

float vividOpacity() {
    float coverage = 0.0;
    [unroll]
    for (int influence = 0; influence < 4; ++influence) {
        coverage += g_BonesAlpha[a_BlendIndices[influence]] * a_BlendWeights[influence];
    }
    return saturate(coverage);
}
#endif

#endif
