#define VIVID_STRIP 1
#define VIVID_EMIT 1
#ifndef TRAILSUBDIVISION
#define TRAILSUBDIVISION 0
#endif
#include "common_particles.h"
#include "particles/project.h"

in vec4 gl_Position;
in vec4 v_Finish;
in vec3 v_InA;
in vec3 v_InB;
in vec2 v_Interval;
in vec4 v_From;
in vec4 v_To;

// Evaluate one cross-section per knot. Keep the endpoints exact so that
// adjacent segments share their boundary even when their widths differ.
[maxvertexcount(2 * (TRAILSUBDIVISION + 2))]
void main() {
    vec4 a = IN[0].gl_Position;
    vec4 b = IN[0].v_Finish;
#if ORIENTATION == 0
    vec3 camera = mul(vec4(g_EyePosition, 1.0), g_ModelMatrixInverse).xyz;
    vec3 ray = normalize(0.5 * (a.xyz + b.xyz) - camera);
#else
    vec3 ray = mul(g_OrientationForward, CAST3X3(g_ModelMatrixInverse));
#endif
    vec3 delta = b.xyz - a.xyz;
    vec3 edgeA = normalize(cross(ray, IN[0].v_InA)) * a.w;
    vec3 edgeB = normalize(cross(ray, delta - (IN[0].v_InB + delta))) * b.w;
    vec3 handleA = a.xyz + 0.15 * IN[0].v_InA;
    vec3 handleB = b.xyz + 0.15 * IN[0].v_InB;
    float phase = 0.0;
    for (int knot = 0; knot < TRAILSUBDIVISION + 2; ++knot) {
        vec3 axis;
        vec3 center;
        vec4 color;
        float row;
        if (knot == 0) {
            center = a.xyz;
            axis = edgeA;
            color = IN[0].v_From;
            row = IN[0].v_Interval.x;
        } else if (knot == TRAILSUBDIVISION + 1) {
            center = b.xyz;
            axis = edgeB;
            color = IN[0].v_To;
            row = IN[0].v_Interval.y;
        } else {
            float t = smoothstep(0.0, 1.0, phase);
            float u = 1.0 - t;
            vec4 basis = vec4(u*u*u, 3.0*t*u*u, 3.0*t*t*u, t*t*t);
            center = a.xyz * basis.x + handleA * basis.y + handleB * basis.z + b.xyz * basis.w;
            axis = mix(edgeA, edgeB, t);
            color = mix(IN[0].v_From, IN[0].v_To, t);
            row = mix(IN[0].v_Interval.x, IN[0].v_Interval.y, t);
        }
        [unroll]
        for (int side = 0; side < 2; ++side) {
            vec3 vertex = side == 0 ? center - axis : center + axis;
#if LIGHTING || REFRACT
            vec3 width = mul(axis, CAST3X3(g_ModelMatrix));
#else
            vec3 width = axis;
#endif
            vec2 uv = vec2(float(side), row);
            OUT.Append(vividProject(vertex, a.xyz, width, cross(width, ray), color, uv, 0.0));
        }
        phase += 1.0 / (TRAILSUBDIVISION + 1);
    }
}
