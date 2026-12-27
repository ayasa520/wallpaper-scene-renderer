uniform float g_Amount; // {"material":"amount","default":1}
uniform float g_Speed; // {"material":"speed","default":1}
#include "fx/oscillator.h"
void main() {
    gl_Position = vividOscillate(g_Texture0Resolution.zw);
}
