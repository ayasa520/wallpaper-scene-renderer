// [COMBO] {"combo":"SKINNING"}
// [COMBO] {"combo":"MORPHING"}
// [COMBO] {"combo":"MORPHING_NORMALS"}
// [COMBO] {"combo":"BONECOUNT"}
#include "base/model_vertex_v1.h"
#include "shadows/project.h"
attribute vec3 a_Position;
#if MORPHING && !(HLSL && SHADERVERSION >= 70)
uniform sampler2D g_Texture1; // {"material":"morph"}
uniform vec4 g_Texture1Texel;
#endif

vec4 vividCaster(out vec3 local) {
    local = a_Position;
#if MORPHING
    ApplyMorphPosition(uint(gl_VertexID), MAKE_MORPH_SAMPLER_ARGUMENT(g_Texture1),
                       MAKE_MORPH_TEXEL_ARGUMENT(g_Texture1Texel), g_MorphOffsets, g_MorphWeights, local);
#endif
    vec4 world;
#if SKINNING
    ApplySkinningPosition(local, a_BlendIndices, a_BlendWeights, world);
#else
    ApplyPosition(local, world);
#endif
    return world;
}
