// [COMBO] {"combo":"LIGHTING","default":1}
varying vec2 v_Uv;
#if HLSL
uniform vec4 g_LCluster_GridParams;
uniform vec4 g_LCluster_ZParams;
#if LIGHTS_DIRECTIONAL
uniform vec4 g_LDirectional_Color[LIGHTS_DIRECTIONAL];
#endif
#ifndef LIGHTS_MAX
#define LIGHTS_MAX 256
#endif
#define VIVID_CLUSTER_WORDS ((LIGHTS_MAX + 31) / 32)
[[vk::binding(30, 0)]] StructuredBuffer<uint> g_LClusterData;

uint vividTileCount(uint index, uint plane) {
    uint seen[VIVID_CLUSTER_WORDS];
    [unroll]
    for (int i = 0; i < VIVID_CLUSTER_WORDS; ++i) seen[i] = 0u;
    for (uint slice = 0u; slice <= uint(g_LCluster_ZParams.z); ++slice) {
        uint entry = g_LClusterData[index + slice * plane];
        uint first = entry & 0xfffffu;
        uint last = first + ((entry >> 20) & 63u) + (entry >> 26);
        for (uint offset = first; offset < last; ++offset) {
            uint light = g_LClusterData[offset];
            if (light < LIGHTS_MAX) seen[light / 32u] |= 1u << (light % 32u);
        }
    }
    uint count = 0u;
    [unroll]
    for (int word = 0; word < VIVID_CLUSTER_WORDS; word++) count += countbits(seen[word]);
    return count;
}

vec3 vividDensityRamp(float count) {
    if (count > 20.0) return vec3(1.0, saturate((count - 20.0) / 30.0), 1.0);
    if (count > 10.0) return vec3(1.0, 0.0, (count - 10.0) / 10.0);
    if (count > 4.0) return vec3(1.0, 1.0 - (count - 4.0) / 6.0, 0.0);
    if (count > 0.0) {
        float rising = (count - 1.0) / 3.0;
        return vec3(rising, 0.55 + 0.45 * rising, 0.0);
    }
#if LIGHTS_DIRECTIONAL
    for (int i = 0; i < LIGHTS_DIRECTIONAL; ++i) {
        if (dot(g_LDirectional_Color[i].rgb, CAST3(1.0)) > 0.0) return vec3(0.0, 0.0, 0.3);
    }
#endif
    return CAST3(0.0);
}
#endif

void main() {
#if HLSL
    vec2 grid = g_LCluster_GridParams.xy;
    uint2 cell = uint2(clamp(v_Uv * grid, 0.0, grid - 1.0));
    uint index = cell.y * uint(grid.x) + cell.x;
    uint count = vividTileCount(index, uint(grid.x) * uint(grid.y));
    float checker = 0.05 * float((cell.x + cell.y) & 1u);
    vec3 color = vividDensityRamp(float(count)) + checker;
#else
    vec3 color = CAST3(0.25);
#endif
    gl_FragColor = vec4(color, 0.333);
}
