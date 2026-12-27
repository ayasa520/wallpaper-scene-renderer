#include "vivid_layer.h"
varying vec4 v_Clip;
void main() {
    v_Clip = vividLayerVertex();
    gl_Position = v_Clip;
}
