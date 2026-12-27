#ifndef VIVID_SCENE_DEPTH_INCLUDED
#define VIVID_SCENE_DEPTH_INCLUDED
uniform vec4 g_DepthLinearizeParams;
uniform vec4 g_DepthLinearizeParamsPerspective;

// Screen depth is a ratio of two affine functions. The render pass
// supplies both sets of coefficients for mixed camera projections.
float vividViewDepth(vec4 coefficients, float depth) {
    vec2 terms = coefficients.xz * depth + coefficients.yw;
    return terms.y / terms.x;
}
float LinearizeSceneDepth(float depth) {
    return vividViewDepth(g_DepthLinearizeParams, depth);
}
float LinearizeSceneDepthPerspective(float depth) {
    return vividViewDepth(g_DepthLinearizeParamsPerspective, depth);
}
float CalculateVolumetricsDepthWeight(float center, float neighbor) {
    float band = max(0.01, 0.02 * abs(center));
    float relative = abs(neighbor - center) / band;
    return 1.0 / (relative * relative + 1.0);
}
#endif
