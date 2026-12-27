#if LIGHTING && !defined(VIVID_LEGACY_LIGHTS_INCLUDED)
#define VIVID_LEGACY_LIGHTS_INCLUDED
#if SHADERVERSION >= 70
#if HLSL
#define LEGACY_CLUSTER_LIGHTS 256
#else
#define LEGACY_CLUSTER_LIGHTS 32
#endif
uniform vec4 g_LCluster_Counts;
uniform vec4 g_LCluster_Origin[LEGACY_CLUSTER_LIGHTS];
uniform vec4 g_LCluster_Direction[LEGACY_CLUSTER_LIGHTS];
uniform vec4 g_LCluster_Color[LEGACY_CLUSTER_LIGHTS];
uniform vec4 g_LCluster_Extra[LEGACY_CLUSTER_LIGHTS];
#endif

// Local lights carry a radius. The fixed arrays pack it with the color,
// whereas a cluster packs it in the fourth component of the origin.
vec3 vividLocalPower(vec3 color, float radius) {
    return (color * radius) * radius;
}

vec3 PerformLighting_Deprecated(vec3 position, vec3 base, vec3 n, vec3 eye,
                               vec3 specularTint, vec3 f0, float roughness, float metal) {
    vec3 sum = CAST3(0.0);
#if SHADERVERSION >= 70
    uint firstTube = uint(g_LCluster_Counts.x);
    uint total = firstTube + uint(g_LCluster_Counts.y);
    for (uint index = 0u; index < total; ++index) {
        vec4 source = g_LCluster_Origin[index];
        vec4 axis = g_LCluster_Direction[index];
        vec3 flux = g_LCluster_Color[index].rgb;
        vec3 offset;
        if (index < firstTube) {
            offset = source.xyz - position;
            float cosine = dot(-normalize(offset), axis.xyz);
            flux *= smoothstep(0.0, 1.0, cosine * axis.w + g_LCluster_Extra[index].x);
        } else {
            offset = PointSegmentDelta(position, source.xyz, axis.xyz);
        }
        sum += ComputePBRLight(n, offset, eye, base, vividLocalPower(flux, source.w),
                               f0, roughness, metal);
    }
#else
#if LIGHTS_POINT
    for (int index = 0; index < LIGHTS_POINT; ++index) {
        vec4 emitter = g_LPoint_Color[index];
        vec3 power = vividLocalPower(emitter.rgb, emitter.w);
        sum += ComputePBRLight(n, g_LPoint_Origin[index].xyz - position, eye, base,
                               power, f0, roughness, metal);
    }
#endif
#if LIGHTS_SPOT
    for (int index = 0; index < LIGHTS_SPOT; ++index) {
        vec4 source = g_LSpot_Origin[index];
        vec4 axis = g_LSpot_Direction[index];
        vec4 emitter = g_LSpot_Color[index];
        vec3 offset = source.xyz - position;
        float facing = dot(-normalize(offset), axis.xyz);
        float cone = smoothstep(axis.w, source.w, facing);
        vec3 power = vividLocalPower(cone * emitter.rgb, emitter.w);
        sum += ComputePBRLight(n, offset, eye, base, power, f0, roughness, metal);
    }
#endif
#if LIGHTS_TUBE
    for (int index = 0; index < LIGHTS_TUBE; ++index) {
        vec4 emitter = g_LTube_Color[index];
        vec3 offset = PointSegmentDelta(position, g_LTube_OriginA[index].xyz,
                                       g_LTube_OriginB[index].xyz);
        sum += ComputePBRLight(n, offset, eye, base, vividLocalPower(emitter.rgb, emitter.w),
                               f0, roughness, metal);
    }
#endif
#endif
#if LIGHTS_DIRECTIONAL
    for (int index = 0; index < LIGHTS_DIRECTIONAL; ++index) {
        vec3 axis = g_LDirectional_Direction[index].xyz;
        sum += ComputePBRLight(n, axis, eye, base, g_LDirectional_Color[index].rgb,
                               f0, roughness, metal);
    }
#endif
    return sum;
}
#endif
