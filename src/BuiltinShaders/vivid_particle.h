#ifndef VIVID_PARTICLE_MATH
#define VIVID_PARTICLE_MATH

void vividParticleAxes(vec3 angles, out vec3 u, out vec3 v) {
    vec3 s = sin(angles);
    vec3 c = cos(angles);
    // Each pair holds one coordinate of both local axes after Z, X and Y rotation.
    vec2 along = vec2(c.z, s.z);
    vec2 across = vec2(-s.z, c.z);
    vec2 tilt = -across * s.x;
    vec2 dx = along * c.y - tilt * s.y;
    vec2 dy = across * c.x;
    vec2 dz = along * s.y + tilt * c.y;
    u = vec3(dx.x, dy.x, dz.x);
    v = vec3(dx.y, dy.y, dz.y);
}

// A stationary point or an exactly edge-on streak has no projected area.
bool vividTrailAxes(vec3 center, vec3 motion, vec3 observer, vec3 limits,
                    out vec3 u, out vec3 v) {
    float speed = length(motion);
    // The camera ray is the first operand so fused multiply-add rounds
    // the same products on the two edges of a narrow streak.
    vec3 ray = center - observer;
    vec3 acrossView = cross(ray, motion);
    u = vec3(0.0, 0.0, 0.0);
    v = u;
    if (!(speed > 0.0) || !(dot(acrossView, acrossView) > 0.0)) return false;
    u = normalize(acrossView);
    float extent = max(min(limits.y, limits.x * speed), limits.z);
    v = (motion / speed) * extent;
    return true;
}

// Solve both cells in row units. Texture padding occupies physical UV
// space but contributes no cells to the animation.
void vividSheetCells(float phase, vec3 grid, float rowWidth, out vec4 origins, out float blend) {
    float timeInCells = phase * grid.z;
    vec2 cells = floor(timeInCells) + vec2(0.0, 1.0);
    cells.y = min(cells.y, grid.z - 1.0);
    vec2 rows = cells * (grid.x / rowWidth);
    vec2 u = frac(rows) * rowWidth;
    vec2 v = floor(rows) * grid.y;
    origins = vec4(u.x, v.x, u.y, v.y);
    blend = frac(timeInCells);
}

vec4 vividViewAxes(vec3 u, vec3 v, vec3 horizontal, vec3 vertical) {
    vec3 unitU = normalize(u);
    vec3 unitV = normalize(v);
    return vec4(dot(horizontal, unitU), dot(horizontal, unitV),
                dot(vertical, unitU), dot(vertical, unitV));
}
#endif
