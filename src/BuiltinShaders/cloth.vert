#include "vivid_layer.h"
uniform float g_Time;
uniform float g_WaveSpeed; // {"material":"Speed","default":0.4}
varying vec4 v_Folds;

void main() {
    gl_Position = vividLayerVertex();
    float travel = g_WaveSpeed * g_Time;
    vec4 grid = a_TexCoord.xyxy * vec4(1.0, 0.3, 1.0, 0.7);
    v_Folds = grid * vec4(0.7, 0.7, 0.3, 0.3) - vec4(travel, 0.0, travel * 0.5, 0.0);
}
