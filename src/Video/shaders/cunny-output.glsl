// Each channel predicts the residuals of one 2x2 quad in row-major order.
// The three luma-only models preserve the bilinearly sampled chroma.
for (int i = 0; i < 4; ++i) {
    ivec2 dstPixel = p * 2 + ivec2(i % 2, i / 2);
    vec2 uv = (vec2(dstPixel) + 0.5) / vec2(imageSize(dst));
    vec4 base = textureLod(inputs[1], uv, 0.0);
#ifdef RGB_RESIDUAL
    base.rgb += vec3(r0[i], r1[i], r2[i]);
#else
    float y = dot(base.rgb, vec3(0.299, 0.587, 0.114));
    base.rgb += clamp(y + r0[i], 0.0, 1.0) - y;
#endif
    imageStore(dst, dstPixel, base);
}
