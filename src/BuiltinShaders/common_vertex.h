#ifndef VIVID_TANGENT_SPACE_INCLUDED
#define VIVID_TANGENT_SPACE_INCLUDED

vec3 vividBitangent(vec3 normal, vec4 tangent) {
    return tangent.w * cross(normal, tangent.xyz);
}

void BuildTangentSpace(mat3 frame, vec3 normal, vec4 tangent, out vec3 u, out vec3 v) {
    u = mul(tangent.xyz, frame);
    v = mul(vividBitangent(normal, tangent), frame);
}

mat3 BuildTangentSpace(mat3 frame, vec3 normal, vec4 tangent) {
    vec3 u, v;
    BuildTangentSpace(frame, normal, tangent, u, v);
    vec3 w = mul(normal, frame);
    return mat3(u, v, w);
}

mat3 BuildTangentSpace(vec3 normal, vec4 tangent) {
    vec3 v = vividBitangent(normal, tangent);
    return mat3(tangent.xyz, v, normal);
}
#endif
