// [COMBO] {"combo":"LEAVESUVMODE"}
#define VIVID_WIND_CASTER 1
#include "shadows/pose.h"
#include "models/wind.h"
attribute vec2 a_TexCoord;
#if NATIVEBLENDPREP == 2
varying vec2 v_Uv;
#endif

void main() {
    vec3 local;
    vec4 world = vividCaster(local);
    world.xyz += vividBend(world.xyz, local, a_TexCoord);
    vividPlaceShadow(world);
#if NATIVEBLENDPREP == 2
    v_Uv = a_TexCoord;
#endif
}
