#ifndef VIVID_NORMAL_INCLUDED
#define VIVID_NORMAL_INCLUDED

// TEXnFORMAT resolves to a token from this public texture format table.
#define FORMAT_RGBA8888 0
#define FORMAT_RGB888 1
#define FORMAT_RGB565 2
#define FORMAT_ETC1_RGB8 3
#define FORMAT_DXT5 4
#define FORMAT_ETC2_RGBA8 5
#define FORMAT_DXT3 6
#define FORMAT_DXT1 7
#define FORMAT_RG88 8
#define FORMAT_R8 9
#define FORMAT_RG1616F 10
#define FORMAT_R16F 11
#define FORMAT_BC7 12

// Two-channel normals store X in red. Packed normals store X in alpha
// and use red for an optional mask. Block-compressed maps use different
// midpoint corrections in the masked and unmasked layouts.
vec4 vividNormal(vec4 data, bool masked) {
#if TEX1FORMAT == FORMAT_RG88
    vec3 packedValues = data.rga;
#else
    vec3 packedValues = data.agr;
#endif
    vec2 midpoint = vec2(1.0, 1.0);
#if (TEX1FORMAT >= 3 && TEX1FORMAT <= 7) || TEX1FORMAT == FORMAT_BC7
    if (masked) midpoint.x = 0.965;
    else midpoint.y = 0.965;
#endif
    vec2 xy = 2.0 * packedValues.xy - midpoint;
    float z = sqrt(saturate(1.0 - xy.x * xy.x - xy.y * xy.y));
    return vec4(xy, z, packedValues.z);
}

vec2 DecompressNormalXY(vec4 data) { return vividNormal(data, false).xy; }
vec3 DecompressNormal(vec4 data) { return vividNormal(data, false).xyz; }
vec4 DecompressNormalWithMask(vec4 data) { return vividNormal(data, true); }
#endif
