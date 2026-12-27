// [COMBO] {"combo":"UVSCROLLING","default":0}
// [COMBO] {"combo":"VERTEXCOLOR","default":0}
// [COMBO] {"combo":"SPRITE","default":0}
#define VIVID_BILLBOARD 1
#include "common_billboard.h"
#include "models/project.h"
attribute vec3 a_Position;
#if !SPRITE
attribute vec3 a_PositionC1;
attribute vec3 a_Normal;
#endif

void main() {
    mat3 bind = CAST3X3(g_AltModelMatrix);
#if SPRITE
    vec2 offset = (a_TexCoord - 0.5) * vec2(1.0, -1.0);
    vec4 position = mul(vec4(offset, 0.0, 1.0), g_AltModelMatrix);
    vec3 n = -NormalizeBillboardDirection(bind[2]);
#if NORMALMAP && (LIGHTING || REFLECTION)
    v_Tangent = NormalizeBillboardDirection(bind[0]);
    v_Bitangent = -NormalizeBillboardDirection(bind[1]);
#endif
#else
    uint joint = 0u;
#if SKINNING
    joint = a_BlendIndices.x;
#endif
    mat3 facing;
    vec3 scale;
    vec4 position = ApplyBillboardPosition(a_PositionC1, joint, facing, scale);
    vec3 axis = mul(bind, a_Normal) / max(scale, 1e-6);
    vec3 n = NormalizeBillboardDirection(mul(axis, facing));
#if NORMALMAP && (LIGHTING || REFLECTION)
    mat3 adj = mat3(cross(bind[1], bind[2]), cross(bind[2], bind[0]), cross(bind[0], bind[1]));
    float det = dot(bind[0], adj[0]);
    vec3 tangent = mul(adj, a_Tangent4.xyz) / det * scale;
    v_Tangent = NormalizeBillboardDirection(mul(tangent, facing));
    float hand = a_Tangent4.w * sign(det) * sign(dot(cross(facing[0], facing[1]), facing[2]));
    v_Bitangent = NormalizeBillboardDirection(cross(n, v_Tangent)) * hand;
#endif
#endif
    vividWriteMesh(position, n);
}
