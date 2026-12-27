#include "base/model_vertex_v1.h"
attribute vec3 a_Position;
attribute vec3 a_Normal;
attribute vec2 a_TexCoord;
uniform mat4 g_ViewProjectionMatrix;
#if MORPHING
uniform sampler2D g_Texture5; // {"hidden":true,"material":"morph"}
uniform vec4 g_Texture5Texel;
#endif
varying vec2 v_Uv;
#if LIGHTING || REFLECTION
uniform vec3 g_EyePosition;
varying vec3 v_Ambient;
varying vec3 v_Normal;
varying vec3 v_World;
varying vec3 v_Eye;
#if NORMALMAP
varying vec3 v_Tangent;
varying vec3 v_Bitangent;
#endif
#endif
#if REFLECTION
varying vec3 v_Projected;
#endif

void main() {
    vec3 local = a_Position;
    vec3 normal = a_Normal;
#if MORPHING
    ApplyMorphPositionNormal(uint(gl_VertexID), MAKE_MORPH_SAMPLER_ARGUMENT(g_Texture5),
                             g_Texture5Texel, g_MorphOffsets, g_MorphWeights, local, normal);
#endif
    vec4 world;
    vec3 direction;
#if SKINNING
    ApplySkinningPositionNormal(local, normal, a_BlendIndices, a_BlendWeights, world, direction);
#else
    ApplyPositionNormal(local, normal, world, direction);
#endif
    gl_Position = mul(world, g_ViewProjectionMatrix);
    v_Uv = a_TexCoord;
#if REFLECTION
    v_Projected = gl_Position.xyw;
#endif
#if LIGHTING || REFLECTION
    vec3 unitNormal = normalize(direction);
    v_World = world.xyz;
    v_Normal = unitNormal;
    v_Eye = g_EyePosition - world.xyz;
    v_Ambient = ApplyAmbientLighting(unitNormal);
#if NORMALMAP
#if SKINNING
    ApplySkinningTangentSpace(normal, a_Tangent4, a_BlendIndices, a_BlendWeights,
                              v_Tangent, v_Bitangent);
#else
    ApplyTangentSpace(normal, a_Tangent4, v_Tangent, v_Bitangent);
#endif
#endif
#endif
}
