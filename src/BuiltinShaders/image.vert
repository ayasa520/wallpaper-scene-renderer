#include "vivid_layer.h"
#if CLIPPINGTARGET
varying vec3 v_Projected;
#endif

void main() {
    gl_Position = vividLayerVertex();
#if CLIPPINGTARGET
    v_Projected = gl_Position.xyw;
#endif
}
