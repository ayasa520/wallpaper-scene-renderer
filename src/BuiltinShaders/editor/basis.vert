// [COMBO] {"combo":"SKINNING"}
// [COMBO] {"combo":"MORPHING"}
// [COMBO] {"combo":"MORPHING_NORMALS"}
// [COMBO] {"combo":"BONECOUNT"}
// [COMBO] {"combo":"HAS_TANGENT"}
#include "base/model_vertex_v1.h"
attribute vec3 a_Position;
attribute vec3 a_Normal;
uniform mat4 g_ViewProjectionMatrix;
uniform float u_VectorType; // {"default":0,"material":"vectortype","hidden":true}
uniform float u_VectorScale; // {"default":1,"material":"vectorscale","hidden":true}
#if HAS_TANGENT && !NORMALMAP
attribute vec4 a_Tangent4;
#endif
#if !MORPHING
in uint gl_VertexID;
#elif !(HLSL && SHADERVERSION >= 70)
uniform sampler2D g_Texture5; // {"material":"morph","hidden":true}
uniform vec4 g_Texture5Texel;
#endif

void main() {
    uint id = uint(gl_VertexID);
    vec3 p = a_Position;
    vec3 n = a_Normal;
#if MORPHING
    ApplyMorphPositionNormal(id >> 1u, MAKE_MORPH_SAMPLER_ARGUMENT(g_Texture5),
                             MAKE_MORPH_TEXEL_ARGUMENT(g_Texture5Texel),
                             g_MorphOffsets, g_MorphWeights, p, n);
#endif
    vec4 base;
    vec3 axis;
#if SKINNING
    ApplySkinningPositionNormal(p, n, a_BlendIndices, a_BlendWeights, base, axis);
#else
    ApplyPositionNormal(p, n, base, axis);
#endif
#if HAS_TANGENT
    if (u_VectorType > 0.5) {
        vec3 u, v;
#if SKINNING
        ApplySkinningTangentSpace(n, a_Tangent4, a_BlendIndices, a_BlendWeights, u, v);
#else
        ApplyTangentSpace(n, a_Tangent4, u, v);
#endif
        axis = u_VectorType < 1.5 ? u : v;
    }
#endif
    if ((id & 1u) != 0u) base.xyz += u_VectorScale * normalize(axis);
    gl_Position = mul(base, g_ViewProjectionMatrix);
}
