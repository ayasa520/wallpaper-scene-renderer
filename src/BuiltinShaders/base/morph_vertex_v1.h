#ifndef MORPH_VERTEX_V1_H
#define MORPH_VERTEX_V1_H

// Texture-based poses reserve element zero for the count and scale.
// The newer layout carries that information in separate uniforms.
#if SHADERVERSION >= 70
#define MORPH_UNIFORM_COUNT 16
#define MORPH_TARGET_INDEX(i) (i)
#define MORPH_TARGET_COUNT(table) g_MorphTargetCount
#define MORPH_POSITION_SCALE(table) g_MorphPositionScale
#if MORPHING
uniform float g_MorphPositionScale;
uniform uint g_MorphTargetCount;
#endif
#else
#define MORPH_UNIFORM_COUNT 12
#define MORPH_UNIFORM_COUNT_UINT 12u
#define MORPH_TARGET_INDEX(i) ((i) + 1u)
#define MORPH_TARGET_COUNT(table) ((table)[0] % MORPH_UNIFORM_COUNT_UINT)
#define MORPH_POSITION_SCALE(table) ((table)[0])
#endif

#if MORPHING
uniform uint g_MorphOffsets[MORPH_UNIFORM_COUNT];
uniform float g_MorphWeights[MORPH_UNIFORM_COUNT];
#endif

#if SHADERVERSION >= 70 && HLSL
#define DECLARE_MORPH_SAMPLER_PARAMETER(arg) uint arg
#define MAKE_MORPH_SAMPLER_ARGUMENT(tex) 0u
#define MAKE_MORPH_TEXEL_ARGUMENT(size) CAST4(0.0)
#if MORPHING
ByteAddressBuffer g_MorphBuffer : register(MORPH_BUFFER_REGISTER);

float DecodeMorphSnorm16(uint word) {
    int signedValue = int(word & 65535u);
    if (signedValue >= 32768) signedValue -= 65536;
    return max(-1.0, float(signedValue) / 32767.0);
}

vec2 vividUnpackPair(uint pair) {
    return vec2(DecodeMorphSnorm16(pair), DecodeMorphSnorm16(pair >> 16u));
}

vec4 LoadMorphBuffer8(uint id) {
    uint2 words = g_MorphBuffer.Load2(id << 3u);
    return vec4(vividUnpackPair(words.x), vividUnpackPair(words.y));
}

void LoadMorphBuffer12(uint id, out vec3 offset, out vec3 tilt) {
    uint3 words = g_MorphBuffer.Load3(12u * id);
    vec2 middle = vividUnpackPair(words.y);
    offset = vec3(vividUnpackPair(words.x), middle.x);
    tilt = vec3(middle.y, vividUnpackPair(words.z));
}
#endif
#else
#define DECLARE_MORPH_SAMPLER_PARAMETER(arg) DECLARE_SAMPLER2D_PARAMETER(arg)
#define MAKE_MORPH_SAMPLER_ARGUMENT(tex) MAKE_SAMPLER2D_ARGUMENT(tex)
#define MAKE_MORPH_TEXEL_ARGUMENT(size) (size)
#endif
#endif
