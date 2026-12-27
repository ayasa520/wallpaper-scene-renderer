#ifndef VIVID_COVERAGE_H
#define VIVID_COVERAGE_H

// Map one pixel's opacity range to the coverage ramp around a half-opacity edge.
// The older programs preserve the unbounded result in floating-point targets.
#if NATIVEBLENDPREP == 2
float vividCoverage(float opacity) {
    float span = max(0.0001, fwidth(opacity));
    float value = 0.5 + (opacity - 0.5) / span;
#if GLSL
    if (value < 0.5) discard;
#endif
    return value;
}
#endif

void ApplyAlphaToCoverage(inout float opacity) {
#if NATIVEBLENDPREP == 2
    opacity = saturate(vividCoverage(opacity));
#endif
}

void vividImageCoverage(inout float opacity) {
#if VIVID_IMAGE_COVERAGE == 3
    opacity = vividCoverage(opacity);
#elif VIVID_IMAGE_COVERAGE == 4
    ApplyAlphaToCoverage(opacity);
#endif
}
#endif
