#ifndef VIVID_RESAMPLE_INCLUDED
#define VIVID_RESAMPLE_INCLUDED

// Only a successfully enhanced color image or its enlarged composition
// target supplies nonzero bounds. The material's own resolution uniforms
// stay in logical texels, including on padded cards.
uniform vec2 g_VividUpscaleSize;

vec2 vividLanczos2(vec2 d) {
    vec2 r = abs(d);
    vec2 a = max(r * 3.14159265, 0.0001);
    return sin(a) / a * sin(0.5 * a) / (0.5 * a) * saturate(sign(2.0 - r));
}

vec4 vividSampleColor(vec2 uv) {
    vec4 original = texSample2D(g_Texture0, uv);
    [branch] if (g_VividUpscaleSize.x <= 0.0) return original;

    uint width, height, levels;
    g_Texture0.GetDimensions(0, width, height, levels);
    vec2 size = vec2(width, height);
    vec2 pixel = uv * size;
    vec2 dx = ddx(pixel), dy = ddy(pixel);
    vec2 footprint = sqrt(dx * dx + dy * dy);
    float reduction = max(footprint.x, footprint.y);
    [branch] if (reduction <= 1.0001) return original;

    // Preserve the ordinary, unsharpened result across alpha boundaries.
    // Linear minification of a straight-alpha mip can pick up arbitrary RGB
    // stored under fully transparent pixels. Use the base image there.
    [branch] if (levels > 1 && reduction > 2.0001) {
        if (original.a >= 1.0) return original;
        return texSample2DLod(g_Texture0, uv, 0.0);
    }

    // Measure each axis in actual input texels. Expand the reconstruction
    // filter when shrinking. For a one-level effect target, bilinear fetches
    // at the centers of fixed 2x2 blocks emulate the first mip. Anchoring that
    // grid to source texels keeps the phase stable as a camera moves or zooms.
    vec2 spacing = 1.0 + step(vec2(2.0001, 2.0001), footprint);
    vec2 ratio = clamp(footprint / spacing, 1.0, 2.0);
    vec2 p = pixel / spacing - 0.5;
    vec2 start = floor(p) - 3.0;
    vec2 f = frac(p);
    vec2 weights[8];
    vec2 total = vec2(0, 0);
    // Each bilinear pair represents two source texels. Integrate both
    // half-pixel offsets so reduction does not overemphasize the center.
    vec2 delta = (spacing - 1.0) * 0.25;
    [unroll] for (int k = 0; k < 8; ++k) {
        vec2 distance = float(k - 3) - f;
        weights[k] = vividLanczos2((distance - delta) / ratio);
        [branch] if (reduction > 2.0001)
            weights[k] += vividLanczos2((distance + delta) / ratio);
        total += weights[k];
    }

    // Let the sampler handle authored repeat/clamp, except when the backing
    // image extends past the visible source. Never fetch from atlas padding.
    bool padded = any(g_VividUpscaleSize < size);
    // Approach the mip chain's encoded RGB average as the footprint
    // widens. Squaring RGB even for very small cards makes fine black and
    // white patterns brighter when an effect replaces a mipmapped source.
    float blend = smoothstep(1.5, 2.0, reduction);
    vec3 sum = vec3(0, 0, 0);
    vec3 low = vec3(1, 1, 1), high = vec3(0, 0, 0);
    float alpha = 1.0;
    int2 radius = min(int2(4, 4), int2(ceil(2.0 * ratio + delta)));
    [loop] for (int y = 4 - radius.y; y < 4 + radius.y; ++y) {
        vec3 row = vec3(0, 0, 0);
        [loop] for (int x = 4 - radius.x; x < 4 + radius.x; ++x) {
            vec2 q = (start + vec2(x, y) + 0.5) * spacing;
            if (padded) q = clamp(q, 0.5, g_VividUpscaleSize - 0.5);
            vec4 tap = texSample2DLod(g_Texture0, q / size, 0.0);
            alpha = min(alpha, tap.a);
            vec3 value = mix(tap.rgb * tap.rgb, tap.rgb, blend);
            low = min(low, value);
            high = max(high, value);
            row += value * weights[x].x;
        }
        sum += row * weights[y].y;
    }
    if (alpha < 1.0) return texSample2DLod(g_Texture0, uv, 0.0);
    // Invert y = (1 - blend) * x² + blend * x without subtracting
    // nearly equal terms at the linear end of the transition.
    vec3 value = clamp(sum / (total.x * total.y), low, high);
    vec3 divisor = sqrt(blend * blend + 4.0 * (1.0 - blend) * value) + blend;
    return vec4(2.0 * value / max(divisor, 0.00001), original.a);
}
#endif
