#include "common_depth.h"
uniform vec4 g_RenderVar0;
uniform vec4 g_RenderVar1;
uniform float g_Radius; // {"default":1,"material":"radius"}
#if SSAOQUALITY >= 4
uniform sampler2DBackBuffer g_Texture1;
uniform vec3 g_ViewRight;
uniform vec3 g_ViewUp;
uniform vec3 g_ViewForward;
#define VIVID_SLICE_COUNT 6
#define VIVID_SLICE_TAPS 6
#elif SSAOQUALITY == 3
#define VIVID_SLICE_COUNT 4
#define VIVID_SLICE_TAPS 5
#else
#define VIVID_SLICE_COUNT 3
#define VIVID_SLICE_TAPS 4
#endif

struct VividOcclusionPoint {
    vec2 uv;
    vec2 pixel;
    vec2 strideUV;
    vec3 ray;
    vec3 eye;
    vec3 plane;
    vec3 normal;
    float z;
    float inverseArea;
};

float vividDepthAt(vec2 uv) {
    if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
    float z = texSample2DLod(g_Texture0, uv, 0.0).r;
#if REVERSEDEPTH
    if (z <= 0.0) return 0.0;
#else
    if (z >= 1.0) return 0.0;
#endif
    return LinearizeSceneDepth(z);
}

vec3 vividDepthDirection(VividOcclusionPoint p, vec2 axis) {
    vec2 stepUV = p.pixel * axis;
    float a = vividDepthAt(p.uv - stepUV);
    float b = vividDepthAt(p.uv + stepUV);
    bool before = a > 0.0 && (b <= 0.0 || abs(a - p.z) < abs(b - p.z));
    float z = before ? a : b;
    if (z <= 0.0) z = p.z;
    vec2 along = axis * p.strideUV * z;
    return p.ray * (before ? p.z - z : z - p.z) + vec3(along, 0.0);
}

vec3 vividOcclusionNormal(VividOcclusionPoint p) {
#if SSAOQUALITY >= 4
    vec2 data = texSample2DBackBuffer(g_Texture1, p.uv, g_Texture0Resolution.xy).rg;
    if (all(data > 0.0)) {
        vec2 oct = data * (255.0 / 127.0) - (128.0 / 127.0);
        float z = 1.0 - abs(oct.x) - abs(oct.y);
        vec2 side = 2.0 * step(0.0, oct) - 1.0;
        vec3 world = vec3(oct - side * saturate(-z), z);
        vec3 n = vec3(dot(world, g_ViewRight), dot(world, g_ViewUp), -dot(world, g_ViewForward));
        if (dot(n, p.plane) < 0.0) n = -n;
        n -= p.eye * min(dot(n, p.eye), 0.0);
        return n / max(length(n), 1e-8);
    }
#endif
    return p.plane;
}

float vividElevation(VividOcclusionPoint p, vec2 d, float horizon) {
    float sampleZ = vividDepthAt(p.uv + p.pixel * d);
    if (sampleZ <= 0.0) return horizon;
    vec3 delta = p.ray * (sampleZ - p.z) + vec3(d * p.strideUV * sampleZ, 0.0);
    float radius2 = dot(delta, delta);
    float dist = sqrt(max(radius2, 1e-8));
    if (dot(p.plane, delta) <= dist * 0.02) return horizon;
    float weight = saturate(1.0 - radius2 * p.inverseArea);
    return mix(horizon, dot(p.eye, delta) / dist - 0.03, weight);
}

vec2 vividOcclusionSlice(VividOcclusionPoint p, vec2 axis, float phase) {
    vec3 tangent = vec3(p.strideUV * axis, 0.0);
    float extent = min(g_Radius / (p.z * length(tangent)), length(g_Texture0Resolution.xy));
    tangent = normalize(tangent - p.eye * dot(p.eye, tangent));
    vec2 n = vec2(dot(p.normal, p.eye), dot(p.normal, tangent));
    float angle = atan2(n.y, max(1e-6, n.x));
    float slope = n.y / max(length(n), 1e-6);
    vec2 horizon = vec2(-slope, slope);

    for (int i = 0; i < VIVID_SLICE_TAPS; ++i) {
        float x = (float(i) + phase) / float(VIVID_SLICE_TAPS);
        vec2 offset = floor(axis * max(1.0, extent * x * x) + 0.5);
        vec2 elevations = vec2(vividElevation(p, offset, -slope), vividElevation(p, -offset, slope));
        horizon = max(horizon, elevations);
    }
    horizon = clamp(horizon, -1.0, 1.0);
    vec2 squareSin = 1.0 - horizon * horizon;
    vec2 segment = acos(horizon) - horizon * sqrt(squareSin);
    float area = n.x * (squareSin.x + squareSin.y) + n.y * (segment.x - segment.y);
    return vec2(area * 0.5, n.x + n.y * angle);
}

vec2 vividVisibility(vec2 uv, vec2 texel) {
    VividOcclusionPoint p = (VividOcclusionPoint)0;
    vec2 index = floor(uv * g_RenderVar1.xy);
    p.uv = (floor(index * g_RenderVar1.zw + 0.5) + 0.5) * texel;
    p.z = vividDepthAt(p.uv);
    if (p.z <= 0.0) return vec2(1.0, 0.0);
    p.pixel = texel;
    vec2 scale = 2.0 / g_RenderVar0.xy;
#if HLSL
    scale.y = -scale.y;
#endif
    p.strideUV = texel * scale;
    p.ray = vec3((p.uv - 0.5) * scale + g_RenderVar0.zw / g_RenderVar0.xy, -1.0);
    float unit = min(abs(p.strideUV.x), abs(p.strideUV.y));
    float radius = g_Radius * (length(p.ray) + unit) / (p.z * unit);
    if (radius <= 1.0) return vec2(1.0, sqrt(p.z));
    p.eye = -p.ray / length(p.ray);
    vec3 dx = vividDepthDirection(p, vec2(1.0, 0.0));
    vec3 dy = vividDepthDirection(p, vec2(0.0, 1.0));
    p.plane = cross(dx, dy);
    float side = dot(p.eye, p.plane) < 0.0 ? -1.0 : 1.0;
    p.plane *= side / max(length(p.plane), 1e-8);
    p.normal = vividOcclusionNormal(p);
    p.inverseArea = 1.0 / max(1e-8, g_Radius * g_Radius);
    vec2 seed = 0.06711056 * index + vec2(index.y, -index.x) * 0.00583715;
    vec2 jitter = frac(52.9829189 * frac(seed));
    vec2 integral = CAST2(0.0);
    for (int i = 0; i < VIVID_SLICE_COUNT; ++i) {
        float angle = (float(i) + jitter.x) * (3.14159265 / float(VIVID_SLICE_COUNT));
        float phase = frac(jitter.y + float(i) * 0.618034);
        integral += vividOcclusionSlice(p, vec2(cos(angle), sin(angle)), phase);
    }
    float light = integral.y > 1e-6 ? saturate(integral.x / integral.y) : 1.0;
    return vec2(mix(1.0, light, smoothstep(1.0, 2.0, radius)), sqrt(p.z));
}
