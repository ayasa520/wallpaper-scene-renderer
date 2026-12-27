#include "base/model_vertex_v1.h"
#include "models/project.h"
attribute vec3 a_Position;
attribute vec3 a_Normal;
#if MORPHING && !(HLSL && SHADERVERSION >= 70)
uniform sampler2D g_Texture5; // {"material":"morph","hidden":true}
uniform vec4 g_Texture5Texel;
#endif

void main() {
    vec3 local = a_Position;
    vec3 n = a_Normal;
#if MORPHING
    ApplyMorphPositionNormal(uint(gl_VertexID), MAKE_MORPH_SAMPLER_ARGUMENT(g_Texture5),
                             MAKE_MORPH_TEXEL_ARGUMENT(g_Texture5Texel),
                             g_MorphOffsets, g_MorphWeights, local, n);
#endif
#if VIVID_FUR
    local = vividFurVertex(local, n, a_TexCoord, v_Shell);
#endif
    vec4 pos;
    vec3 normal;
#if SKINNING
    ApplySkinningPositionNormal(local, n, a_BlendIndices, a_BlendWeights, pos, normal);
#else
    ApplyPositionNormal(local, n, pos, normal);
#endif
#if VIVID_FOLIAGE
    pos.xyz += vividBend(pos.xyz, local, a_TexCoord);
#endif
#if NORMALMAP && (LIGHTING || REFLECTION || VIVID_CHROMA)
#if SKINNING
    ApplySkinningTangentSpace(n, a_Tangent4, a_BlendIndices, a_BlendWeights, v_Tangent, v_Bitangent);
#else
    ApplyTangentSpace(n, a_Tangent4, v_Tangent, v_Bitangent);
#endif
#if VIVID_GEN3
    v_Tangent = normalize(v_Tangent);
    v_Bitangent = normalize(v_Bitangent);
#endif
#endif
#if VIVID_GEN3 || VIVID_GEN4
    normal = normalize(normal);
#endif
    vividWriteMesh(pos, normal);
#if VIVID_FOLIAGE && FOLIAGEDEBUG
    v_Ambient = vec4(vividLeafWeights(pos.xyz, local, a_TexCoord), 1.0);
#endif
}
