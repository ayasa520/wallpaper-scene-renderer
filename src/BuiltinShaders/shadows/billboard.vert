// [COMBO] {"combo":"SKINNING"}
// [COMBO] {"combo":"BONECOUNT"}
// [COMBO] {"combo":"VERTEXCOLOR"}
#define BILLBOARD_SHADOW_PASS 1
#include "common_billboard.h"
#include "shadows/project.h"
#include "shadows/uv.h"
attribute vec3 a_PositionC1;
#if NATIVEBLENDPREP == 2 && VERTEXCOLOR
attribute vec4 a_Color4u;
varying float v_Opacity;
#endif

void main() {
    uint bone = 0u;
#if SKINNING
    bone = a_BlendIndices.x;
#endif
    mat3 frame;
    vec3 size;
    vec4 pivot = ApplyBillboardPosition(a_PositionC1, bone, vividShadowProjection(), frame, size);
    vividPlaceShadow(pivot);
#if NATIVEBLENDPREP == 2
    v_Uv = vividCasterUV();
#if VERTEXCOLOR
    v_Opacity = a_Color4u.a;
#endif
#endif
}
