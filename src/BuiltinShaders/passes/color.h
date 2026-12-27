#ifndef VIVID_TRANSFER_INCLUDED
#define VIVID_TRANSFER_INCLUDED

vec3 vividDecodeSRGB(vec3 encoded) {
    vec3 toe = encoded / 12.92;
    vec3 shoulder = pow((encoded + 0.055) / 1.055, CAST3(2.4));
    vec3 high = step(0.04045, encoded);
    return high * shoulder + (1.0 - high) * toe;
}

vec3 vividLuminanceWeights() {
    return vec3(0.299, 0.587, 0.114);
}
#endif
