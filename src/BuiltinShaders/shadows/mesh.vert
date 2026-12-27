#include "shadows/pose.h"
#include "shadows/uv.h"

void main() {
    vec3 local;
    vividPlaceShadow(vividCaster(local));
#if NATIVEBLENDPREP == 2
    v_Uv = vividCasterUV();
#endif
}
