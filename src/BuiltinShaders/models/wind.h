#include "common_foliage.h"
uniform float g_Time;
uniform float g_SpeedLeaves; // {"material":"foliagespeedleaves","default":5}
uniform float g_SpeedBase; // {"material":"foliagespeedbase","default":1}
#if VIVID_WIND_CASTER
uniform float g_StrengthLeaves; // {"material":"foliagestrengthleaves"}
uniform float g_StrengthBase; // {"material":"foliagestrengthbase"}
#else
uniform float g_StrengthLeaves; // {"material":"strengthleaves","default":0.015}
uniform float g_StrengthBase; // {"material":"strengthbase","default":0.04}
#endif
uniform float g_Phase; // {"material":"foliagephase","default":0}
uniform float g_FoliageScale; // {"material":"foliagescale","default":3}
uniform float g_Direction; // {"material":"scrolldirection","default":0}
uniform float g_CutOff; // {"material":"foliagecutoff","default":0.2}
uniform float g_TreeHeight; // {"material":"foliageheight","default":5}
uniform float g_TreeRadius; // {"material":"foliageradius","default":0.5}
uniform vec2 g_FoliageUVBounds; // {"material":"foliageuvbounds","default":"0 1","conversion":"startdelta"}

vec2 vividLeafMask(vec2 uv) {
#if LEAVESUVMODE
    return uv;
#else
    return CAST2(1.0);
#endif
}

vec3 vividBend(vec3 world, vec3 local, vec2 uv) {
    vec2 coordinates = vividLeafMask(uv);
    return CalcFoliageAnimation(world, local, coordinates, g_Direction, g_Time,
                                g_SpeedLeaves, g_SpeedBase, g_StrengthLeaves, g_StrengthBase,
                                g_Phase, g_FoliageScale, g_CutOff, g_TreeHeight,
                                g_TreeRadius, g_FoliageUVBounds);
}

vec3 vividLeafWeights(vec3 world, vec3 local, vec2 uv) {
    float height = smoothstep(0.0, g_TreeHeight, local.y);
    float a = g_TreeRadius * g_TreeRadius;
    float b = g_TreeRadius;
    float distance2 = dot(local.xz, local.xz);
    float extent = smoothstep(min(a, b), max(a, b), distance2);
#if FOLIAGEDEBUG == 2
    return vec3(0.0, height, 0.0);
#elif FOLIAGEDEBUG == 3
    return vec3(extent, 0.0, 0.0);
#elif FOLIAGEDEBUG == 4
    return CAST3(CalcLeavesUVWeight(vividLeafMask(uv), g_FoliageUVBounds));
#elif FOLIAGEDEBUG == 5
    return CAST3(step(0.0, sin(world.y * g_FoliageScale * 6.666)));
#else
    return vec3(extent, height, 0.0);
#endif
}
