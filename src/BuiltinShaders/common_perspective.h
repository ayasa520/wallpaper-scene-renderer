#ifndef VIVID_QUAD_INCLUDED
#define VIVID_QUAD_INCLUDED

float vividArea(vec2 u, vec2 v) {
    return u.x * v.y - u.y * v.x;
}

mat3 squareToQuad(vec2 a, vec2 b, vec2 c, vec2 d) {
    vec2 along = b - c;
    vec2 across = d - c;
    vec2 residual = (a - b) + c - d;
    float area = vividArea(along, across);
    mat3 basis;
    basis[2] = vec3(a, 1.0);
    if (area != 0.0 && any(residual != vec2(0.0, 0.0))) {
        vec2 slope = vec2(vividArea(residual, across), vividArea(along, residual)) * (1.0 / area);
        basis[0] = vec3(b - a + b * slope.x, slope.x);
        basis[1] = vec3(d - a + d * slope.y, slope.y);
    } else {
        basis[0] = vec3(b - a, 0.0);
        basis[1] = vec3(c - b, 0.0);
    }
    return basis;
}

#if HLSL
vec3 vividMinors(vec3 a, vec3 b) {
    // Evaluate each cofactor in column order. A native cross product can
    // round a different product first on fused multiply-add hardware.
    return vec3(vividArea(a.yz, b.yz), -vividArea(a.xz, b.xz), vividArea(a.xy, b.xy));
}

// The shader bridge treats a matrix in an authored row-vector multiply
// as a column transform. Emit the dual basis in that same convention.
mat3 inverse(mat3 basis) {
    mat3 dual;
    dual[0] = vividMinors(basis[1], basis[2]);
    dual[1] = -vividMinors(basis[0], basis[2]);
    dual[2] = vividMinors(basis[0], basis[1]);
    vec3 terms = basis[0] * dual[0];
    return dual / (terms.x + terms.y + terms.z);
}
#endif
#endif
