#ifndef VIVID_CUBE_PROJECTED
#define VIVID_CUBE_PROJECTED
vec4 CalculateProjectedCoordsPoint(vec3 position, vec3 light, vec2 projection, vec4 depth, vec4 atlas) {
    // Three rows for X, Y and Z, with positive and negative faces in
    // adjacent columns. Break edge ties in axis order to avoid seams.
    vec3 ray = position - light;
    vec3 size = abs(ray);
    float magnitude = max(size.x, max(size.y, size.z));
    float axis;
    float direction;
    vec2 plane;
    if (magnitude == size.x) {
        axis = 0.0;
        direction = ray.x;
        plane = vec2(ray.x < 0.0 ? -ray.z : ray.z, ray.y);
    } else if (magnitude == size.y) {
        axis = 1.0;
        direction = ray.y;
        plane = vec2(ray.x, ray.y < 0.0 ? -ray.z : ray.z);
    } else {
        axis = 2.0;
        direction = ray.z;
        plane = vec2(ray.z < 0.0 ? ray.x : -ray.x, ray.y);
    }
    vec2 cell = vec2(direction < 0.0 ? 1.0 : 0.0, axis);
    vec2 stride = vec2(0.5, 0.3333) * atlas.zw;
    vec2 origin = atlas.xy + stride * cell;
    vec2 clipZW = depth.yw - magnitude * depth.xz;
    vec2 scale = projection * vec2(0.5, -0.5);
    vec2 uv = (plane / clipZW.y) * scale + 0.5;
    if (clipZW.y <= 0.0) uv.y = 2.0;
    return vec4(uv * stride + origin, clipZW.x / clipZW.y, clipZW.y);
}
#endif
