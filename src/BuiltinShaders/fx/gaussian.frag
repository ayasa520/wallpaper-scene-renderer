uniform sampler2D g_Texture0;
// Store the symmetric kernels from center to edge. Accumulate in
// scanline order to keep rounding stable between the two passes.
#if KERNEL == 2
varying vec2 v_Taps[3];
#define VIVID_RADIUS 1
static const float vividWeights[2] = { 0.5, 0.25 };
#elif KERNEL == 1
varying vec2 v_Taps[7];
#define VIVID_RADIUS 3
static const float vividWeights[4] = { 0.214607, 0.189879, 0.131514, 0.071303 };
#else
varying vec2 v_Taps[13];
#define VIVID_RADIUS 6
static const float vividWeights[7] = {
    0.171834, 0.156756, 0.119007, 0.075189, 0.039533, 0.017298, 0.006299
};
#endif

void main() {
    vec4 sum = vec4(0.0, 0.0, 0.0, 0.0);
    for (int i = 0; i <= VIVID_RADIUS * 2; ++i)
        sum += texSample2D(g_Texture0, v_Taps[i]) * vividWeights[abs(i - VIVID_RADIUS)];
    gl_FragColor = sum;
}
