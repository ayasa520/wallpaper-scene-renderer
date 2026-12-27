uniform float g_Amount; // {"material":"amount","default":0.2}
uniform float g_Speed; // {"material":"speed","default":2}
#include "fx/oscillator.h"
void main() {
    gl_Position = vividOscillate(g_Texture0Resolution.xy);
}
