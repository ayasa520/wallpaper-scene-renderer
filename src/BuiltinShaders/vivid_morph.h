#ifndef VIVID_MORPH_INCLUDED
#define VIVID_MORPH_INCLUDED
#include "base/morph_vertex_v1.h"

#if MORPHING
#if HLSL
in uint gl_VertexID;
#endif

vec2 vividMorphUV(uint index, vec4 texel) {
    uint column = index % uint(texel.z);
    uint row = index / uint(texel.w);
    return vec2(column, row) * texel.xy + 0.5 * texel.xy;
}

void ApplyMorphPositionNormal(uint vertex, DECLARE_MORPH_SAMPLER_PARAMETER(image), vec4 texel,
                              uint offsets[MORPH_UNIFORM_COUNT], float weights[MORPH_UNIFORM_COUNT],
                              inout vec3 position, inout vec3 normal) {
    vec3 displacement = vec3(0.0, 0.0, 0.0);
    vec3 tilt = vec3(0.0, 0.0, 0.0);
    uint count = MORPH_TARGET_COUNT(offsets);
    for (uint i = 0u; i < count; ++i) {
        uint target = MORPH_TARGET_INDEX(i);
        uint index = vertex + offsets[target];
#if HLSL && SHADERVERSION >= 70
#if MORPHING_NORMALS
        vec3 xyz, delta;
        LoadMorphBuffer12(index, xyz, delta);
#else
        vec3 xyz = LoadMorphBuffer8(index).xyz;
#endif
#else
        // Three position components plus an optional normal form a
        // continuous stream, so a vertex can straddle two RGBA texels.
#if MORPHING_NORMALS
        uint channel = index * 6u;
#else
        uint channel = index * 3u;
#endif
        uint lane = channel & 3u;
        vec4 low = texSample2DLod(image, vividMorphUV(channel >> 2u, texel), 0.0);
        vec4 high = texSample2DLod(image, vividMorphUV((channel >> 2u) + 1u, texel), 0.0);
        // Preserve interpolation at the endpoints. A direct swizzle can
        // round differently enough to reorder overlapping depth samples.
        vec3 across = vec3(low.zw, high.x);
        vec3 tail = vec3(low.w, high.xy);
#if MORPHING_NORMALS
        float second = step(1.0, float(lane));
        vec3 xyz = mix(low.xyz, across, second);
        vec3 delta = mix(tail, high.yzw, second);
#else
        vec3 shift = step(vec3(1.0, 2.0, 3.0), float(lane));
        vec3 right = mix(across, tail, shift.z);
        vec3 xyz = mix(low.xyz, mix(low.yzw, right, shift.y), shift.x);
#endif
#endif
        displacement += xyz * weights[target];
#if MORPHING_NORMALS
        tilt += delta * weights[target];
#endif
    }
    position += displacement * MORPH_POSITION_SCALE(weights);
#if MORPHING_NORMALS
    normal = normalize(normal + tilt * 3.465);
#endif
}

void ApplyMorphPosition(uint vertex, DECLARE_MORPH_SAMPLER_PARAMETER(image), vec4 texel,
                        uint offsets[MORPH_UNIFORM_COUNT], float weights[MORPH_UNIFORM_COUNT],
                        inout vec3 position) {
    vec3 unused = vec3(0.0, 0.0, 1.0);
    ApplyMorphPositionNormal(vertex, MAKE_MORPH_SAMPLER_ARGUMENT(image), texel, offsets, weights,
                             position, unused);
}
#endif

#endif
