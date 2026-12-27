#ifndef VIVID_MATH_INCLUDED
#define VIVID_MATH_INCLUDED
#define M_PI 3.141592653589793
#define M_PI_2 6.283185307179586
#define M_PI_HALF 1.5707963267948966
#define SQRT_2 1.4142135623730951
#define SQRT_3 1.7320508075688772

vec2 rotateVec2(vec2 v, float radiansIn) {
    vec2 axis = vec2(cos(radiansIn), sin(radiansIn));
    vec2 horizontal = v.x * axis;
    return vec2(horizontal.x - v.y * axis.y, horizontal.y + v.y * axis.x);
}

float greyscale(vec3 rgb) {
    return dot(rgb, vec3(0.11, 0.59, 0.3));
}

vec3 hsv2rgb(vec3 hsv) {
    // Include the full turn before wrapping red. The extra addition affects
    // rounding when several color grading passes are chained.
    vec3 phases = frac(hsv.x + vec3(1.0, 2.0/3.0, 1.0/3.0));
    vec3 saturated = saturate(abs(6.0 * phases - 3.0) - 1.0);
    return mix(vec3(1.0, 1.0, 1.0), saturated, hsv.y) * hsv.z;
}

vec3 rgb2hsv(vec3 rgb) {
    float high = max(rgb.r, max(rgb.g, rgb.b));
    float delta = high - min(rgb.r, min(rgb.g, rgb.b));
    float inv = 6.0 * delta + 1e-10;
    float hue;
    if (high == rgb.r) {
        hue = rgb.g >= rgb.b ? (rgb.g - rgb.b) / inv : 1.0 - (rgb.b - rgb.g) / inv;
    } else if (high == rgb.g) {
        hue = 1.0/3.0 - (rgb.r - rgb.b) / inv;
    } else {
        hue = 2.0/3.0 + (rgb.r - rgb.g) / inv;
    }
    return vec3(hue, delta / (high + 1e-10), high);
}
#endif
