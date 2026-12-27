#ifndef VIVID_CONTACT_SHADOWS
#define VIVID_CONTACT_SHADOWS
uniform sampler2D g_TextureShadowAtlasRaw;

#if LIGHTS_SHADOW_MAPPING_QUALITY == 3
#define SHADOW_PCSS_MAX_RADIUS 12.0
#else
#define SHADOW_PCSS_MAX_RADIUS 24.0
#endif
#define SHADOW_PCSS_BASELINE_FILTER_RADIUS 1.0
#define SHADOW_PCSS_FILTER_8_MAX_RADIUS 4.0
#define SHADOW_PCSS_BLOCKER_DEPTH_EPSILON_SCALE 2.5e-7
#define SHADOW_PCSS_BLOCKER_DEPTH_EPSILON_MIN 1e-10
#define SHADOW_PCSS_INITIAL_INPUT_WEIGHT 1e-6
#ifndef SHADOW_PCSS_STAGE
#define SHADOW_PCSS_STAGE(fn) fn
#endif

vec4 GetShadowAtlasBounds(vec4 tile) {
    vec2 texel = g_TextureShadowAtlasTexel.xy;
    return vec4(tile.xy + texel, tile.xy + tile.zw - texel);
}

vec4 GetPointShadowAtlasBounds(vec2 uv, vec4 tile) {
    vec2 cell = tile.zw * vec2(0.5, 0.3333);
    vec2 id = clamp(floor((uv - tile.xy) / cell), CAST2(0.0), vec2(1.0, 2.0));
    vec2 start = tile.xy + id * cell + g_TextureShadowAtlasTexel.xy;
    return vec4(start, start + cell - 2.0 * g_TextureShadowAtlasTexel.xy);
}

vec2 GetPcssRadius(vec4 region, float size) {
    vec2 extent = (region.zw - region.xy) * 0.25;
    return min(extent, (size * SHADOW_PCSS_MAX_RADIUS) * g_TextureShadowAtlasTexel.xy);
}

vec2 GetPcssFilterRadius(vec4 region, float size) {
    return GetPcssRadius(region, size);
}

bool UsePcssBaselineShadowMapping(float size) {
    return size * SHADOW_PCSS_MAX_RADIUS <= SHADOW_PCSS_BASELINE_FILTER_RADIUS;
}

bool IsPcssFootprintInsideAtlas(vec2 uv, vec2 radius, vec4 region) {
    return all(min(uv - region.xy, region.zw - uv) >= radius);
}

float PerformPcssBaselineShadowMapping(vec3 p, vec4 region) {
    float visible = 0.0;
    [unroll] for (int corner = 0; corner < 4; ++corner) {
        vec2 shift = vec2(float(corner & 1), float(corner >> 1)) - 0.5;
        vec2 uv = clamp(p.xy + shift * g_TextureShadowAtlasTexel.xy, region.xy, region.zw);
        visible += texSample2DCompare(g_TextureShadowAtlas, uv, p.z).r;
    }
    return visible * 0.25;
}

float LinearizeShadowDepth(float z, vec4 projection) {
    vec2 ratio = projection.xy - z * projection.zw;
    return abs(ratio.y / ratio.x);
}

vec2 CalculateShadowReceiverDepthGradient(vec3 dx, vec3 dy) {
    // The receiver plane in UVZ has slope -normal.xy / normal.z.
    vec3 n = cross(dx, dy);
    return -n.xy * (sign(n.z) / max(abs(n.z), 1e-12));
}

float GetPcssTapReceiverDepth(float z, vec2 slope, vec2 stepUV) {
    return z + dot(stepUV, slope);
}

float ShadowFilterHash(vec2 pixel) {
    float phase = dot(pixel, vec2(0.06711056, 0.00583715));
    return frac(frac(phase) * 52.9829189);
}

vec2 GetShadowFilterRotation(vec2 pixel) {
    float radians = 2.0 * (ShadowFilterHash(pixel) * M_PI);
    return vec2(cos(radians), sin(radians));
}

vec2 SampleShadowBlocker(vec2 center, vec2 delta, vec4 limit, float depth, vec2 slope, bool bounded) {
    if (bounded) delta = clamp(delta, limit.xy, limit.zw);
    float z = GetPcssTapReceiverDepth(depth, slope, delta);
    float hit = texSample2DLod(g_TextureShadowAtlasRaw, center + delta, 0.0).r;
    float epsilon = max(SHADOW_PCSS_BLOCKER_DEPTH_EPSILON_MIN,
                        SHADOW_PCSS_BLOCKER_DEPTH_EPSILON_SCALE * abs(z));
#if REVERSEDEPTH
    float mask = step(z + epsilon, hit);
#else
    float mask = step(hit, z - epsilon);
#endif
    return vec2(hit * mask, mask);
}

float SampleShadowFilter(vec2 center, vec2 delta, vec4 limit, float depth, vec2 slope, bool bounded) {
    if (bounded) delta = clamp(delta, limit.xy, limit.zw);
    float z = GetPcssTapReceiverDepth(depth, slope, delta);
    return texSample2DCompare(g_TextureShadowAtlas, center + delta, z).r;
}

vec2 SamplePcssBlocker(vec2 uv, vec2 disk, vec2 u, vec2 v, vec4 limit, float z, vec2 slope, bool bounded) {
    return SampleShadowBlocker(uv, u * disk.x + v * disk.y, limit, z, slope, bounded);
}

float SamplePcssFilter(vec2 uv, vec2 disk, vec2 u, vec2 v, vec4 limit, float z, vec2 slope, bool bounded) {
    return SampleShadowFilter(uv, u * disk.x + v * disk.y, limit, z, slope, bounded);
}

// Keep the center in the blocker kernel. It supplies a local depth gap for
// rejecting a large filter that would cross the receiver itself.
vec2 FindShadowBlockers(vec2 uv, vec2 radius, vec4 region, float depth, vec2 angle,
                        vec2 slope, out vec2 center, bool bounded) {
    const vec4 xs[4] = {
        vec4(0.28633652, -0.73589962, 0.62471055, -0.10233273),
        vec4(0.51415288, -0.65340773, -0.13427741, 0.0),
        vec4(0.22542458, -0.37492577, -0.41580619, 0.95594422),
        vec4(-0.01110325, -0.01168979, -0.83326254, 0.53822193)
    };
    const vec4 ys[4] = {
        vec4(0.46523051, 0.30979003, 0.13122610, 0.73196253),
        vec4(-0.69888179, -0.56339701, -0.55000956, 0.0),
        vec4(-0.28203983, 0.56106628, -0.15951794, -0.13834484),
        vec4(-0.85195403, 0.33651771, -0.13466218, 0.83174591)
    };
    vec2 u = angle * radius;
    vec2 v = vec2(-angle.y, angle.x) * radius;
    vec4 offsets = region - uv.xyxy;
    center = CAST2(0.0);
    vec2 stats = CAST2(0.0);
    [unroll] for (int i = 0; i < 16; ++i) {
        vec2 xy = vec2(xs[i / 4][i % 4], ys[i / 4][i % 4]);
        vec2 tap = SamplePcssBlocker(uv, xy, u, v, offsets, depth, slope, bounded);
        if (i == 7) center = tap;
        stats += tap;
    }
    return stats;
}

bool vividCrossesReceiver(vec2 center, float z, vec2 slope, vec2 extent, vec4 offsets, bool bounded) {
    if (center.y <= 0.5) return false;
#if REVERSEDEPTH
    float gap = center.x - z;
#else
    float gap = z - center.x;
    slope = -slope;
#endif
    vec2 excursion = abs(slope) * extent;
    if (bounded) {
        vec2 lo = clamp(-extent, offsets.xy, offsets.zw);
        vec2 hi = clamp(extent, offsets.xy, offsets.zw);
        excursion = max(slope * lo, slope * hi);
    }
    return gap > 0.0 && excursion.x + excursion.y >= gap;
}

float FilterPcssShadow(vec2 uv, vec2 radius, vec4 region, float depth, vec2 angle, vec2 slope,
                       vec2 center, bool bounded) {
    vec4 offsets = region - uv.xyxy;
    vec2 u = angle * radius;
    vec2 v = vec2(-angle.y, angle.x) * radius;
    if (vividCrossesReceiver(center, depth, slope, abs(u) + abs(v), offsets, bounded))
        return PerformPcssBaselineShadowMapping(vec3(uv, depth), region);

    // The first eight locations cover the entire disc. Only a wide
    // penumbra needs the interleaved second set of eight comparisons.
    const vec4 xs[4] = {
        vec4(-0.32164269, 0.14229741, 0.44650256, 0.97716871),
        vec4(0.39966290, -0.46307404, -0.14016273, -0.77763429),
        vec4(-0.72364875, -0.23283128, 0.11958125, 0.68885031),
        vec4(0.31590799, 0.29272225, -0.02973319, -0.73531838)
    };
    const vec4 ys[4] = {
        vec4(-0.35554341, -0.80541915, -0.30404738, -0.14497676),
        vec4(0.50836998, 0.75782780, 0.16868643, 0.04540837),
        vec4(-0.57113181, -0.69954008, -0.39372167, 0.07787164),
        vec4(0.08959840, 0.90806967, 0.59508741, 0.43371221)
    };
    vec2 width = radius * g_TextureShadowAtlasTexel.zw;
    float sum = 0.0;
    [unroll] for (int i = 0; i < 16; ++i) {
        if (i == 8 && max(width.x, width.y) <= SHADOW_PCSS_FILTER_8_MAX_RADIUS)
            return sum * 0.125;
        vec2 xy = vec2(xs[i / 4][i % 4], ys[i / 4][i % 4]);
        sum += SamplePcssFilter(uv, xy, u, v, offsets, depth, slope, bounded);
    }
    return sum * 0.0625;
}

// Both projections search the same footprint. Only the conversion from
// average blocker depth to penumbra width depends on the projection.
float vividContact(vec3 p, vec4 bounds, vec4 projection, float scale, bool directional,
                   vec2 slope, vec2 rotation, vec2 span, bool bounded) {
    vec2 center;
    vec2 hits = FindShadowBlockers(p.xy, span, bounds, p.z, rotation, slope, center, bounded);
    if (hits.y < 0.5) return 1.0;
    float z = hits.x / hits.y;
    float factor;
    if (directional) {
        factor = abs(p.z - z) * projection.y;
    } else {
        float occluder = LinearizeShadowDepth(z, projection);
        float distanceToLight = LinearizeShadowDepth(p.z, projection);
        factor = (distanceToLight - occluder) / max(occluder, 1e-6);
    }
    float size = saturate(factor) * scale;
    if (UsePcssBaselineShadowMapping(size)) return PerformPcssBaselineShadowMapping(p, bounds);
    vec2 radius = GetPcssFilterRadius(bounds, size);
    return FilterPcssShadow(p.xy, radius, bounds, p.z, rotation, slope, center, bounded);
}

float PerformPerspectivePcss(vec3 p, vec4 bounds, vec4 projection, float size, vec2 slope,
                              vec2 rotation, vec2 radius, bool bounded) {
    return vividContact(p, bounds, projection, size, false, slope, rotation, radius, bounded);
}

float PerformDirectionalPcss(vec3 p, vec4 bounds, vec4 light, vec2 slope, vec2 rotation,
                              vec2 radius, bool bounded) {
    return vividContact(p, bounds, light, light.x, true, slope, rotation, radius, bounded);
}

float vividContactAtPixel(vec3 p, vec4 bounds, vec4 data, float size, bool directional,
                          vec2 pixel, vec2 slope) {
    if (size <= 1e-4) return PerformPcssBaselineShadowMapping(p, bounds);
    vec2 radius = GetPcssRadius(bounds, size);
    vec2 rotation = GetShadowFilterRotation(pixel);
    bool bounded = !IsPcssFootprintInsideAtlas(p.xy, radius, bounds);
    return vividContact(p, bounds, data, size, directional, slope, rotation, radius, bounded);
}

float PerformPerspectivePcss(vec3 p, vec4 bounds, vec4 projection, float size, vec2 pixel, vec2 slope) {
    return vividContactAtPixel(p, bounds, projection, size, false, pixel, slope);
}

float PerformDirectionalPcss(vec3 p, vec4 bounds, vec4 light, vec2 pixel, vec2 slope) {
    return vividContactAtPixel(p, bounds, light, light.x, true, pixel, slope);
}

float vividInitialShadow(vec3 p, vec4 bounds, vec4 data, float level, vec2 pixel, vec2 slope) {
    vec2 uv = pixel + slope + data.xy;
    float z = texSample2DLod(g_TextureShadowAtlasRaw, uv, data.z + data.w + level).r;
    return mix(PerformPcssBaselineShadowMapping(p, bounds), saturate(z), SHADOW_PCSS_INITIAL_INPUT_WEIGHT);
}

float PerformPerspectivePcssInitial(vec3 p, vec4 bounds, vec4 projection, float size,
                                     vec2 pixel, vec2 slope) {
    return vividInitialShadow(p, bounds, projection, size, pixel, slope);
}

float PerformDirectionalPcssInitial(vec3 p, vec4 bounds, vec4 light, vec2 pixel, vec2 slope) {
    return vividInitialShadow(p, bounds, light, 0.0, pixel, slope);
}

vec2 vividTileSlope(vec4 tile, vec3 dx, vec3 dy) {
    vec3 scale = vec3(tile.zw, 1.0);
    return CalculateShadowReceiverDepthGradient(dx * scale, dy * scale);
}
#endif
