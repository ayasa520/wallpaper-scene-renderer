#include "common.h"

// Four oscillators run at different rates. Choose a separate response
// curve on the rising and falling halves of each cycle.
float vividJitter(float clockValue, float phase, vec2 friction) {
    vec4 rates = vec4(1.0, -0.16161616, 0.0083333, -0.00019841);
    vec4 cycle = frac((clockValue / M_PI_2) * rates) * M_PI_2 + phase;
    vec4 height = sin(cycle) * 0.498 + 0.5;
    vec4 falling = 1.0 - pow(1.0 - height, CAST4(friction.x));
    vec4 rising = pow(height, CAST4(friction.y));
    vec4 jitter = mix(falling, rising, step(CAST4(0.0), cos(cycle)));
    return dot(jitter, CAST4(0.5));
}
