#include "quick/prism.h"
#if PHOTO_DEPTH_CLIP
uniform sampler2D g_Texture1;
#endif
uniform sampler2D g_Texture2;
uniform float u_Brightness; // {"default":1,"material":"brightness"}
uniform float u_Alpha; // {"default":1,"material":"opacity"}
uniform float u_Feather; // {"default":1,"material":"feather"}
uniform float u_Extinction; // {"default":0.06,"material":"extinction"}
uniform vec3 u_FogColor; // {"default":"1 1 1","type":"color","material":"fogcolor"}
#include "quick/fog_integral.h"

float vividIntersectFace(float a, float b) {
    float back = max(0.0, a);
    return b >= 0.0 ? 1.0 : back / (back - b);
}

void vividTrim(inout vec2 interval, float a, float b) {
    if (a < 0.0) interval.x = max(interval.x, 1.0 - vividIntersectFace(b, a));
    else interval.y = min(interval.y, vividIntersectFace(a, b));
}

float vividPrismLimit(float lift, float liftAtEye) {
    float limit = vividIntersectFace(v_Back.x, v_Observer.x);
    limit = min(limit, vividIntersectFace(v_Back.y, v_Observer.y));
    float a = 1.0 - v_Back.x - v_Back.y;
    float b = 1.0 - v_Observer.x - v_Observer.y;
    limit = min(limit, vividIntersectFace(a, b));
    return min(limit, vividIntersectFace(v_Back.w + lift - v_Back.z,
                                         v_Observer.w + liftAtEye - v_Observer.z));
}

vec2 vividPhotoOffset(vec2 delta, vec4 dx, vec4 dy, float determinant) {
    vec2 scale = vividSolve(delta, dx.xy, dy.xy, determinant);
    return scale.x * dx.zw + scale.y * dy.zw;
}

float vividPhotoProjection(inout VividFogRay ray, inout vec2 interval) {
    vec4 dx = ddx(v_Photo);
    vec4 dy = ddy(v_Photo);
    float determinant = vividDet(dx.xy, dy.xy);
    float threshold = max(abs(dx.x * dy.y), abs(dx.y * dy.x)) * 1e-5;
    ray.projected = abs(determinant) > threshold && v_Project.z > 0.0;
    ray.photo = CAST2(0.0);
    ray.heightUV = CAST3(0.0);
    if (!ray.projected) return 0.0;

    vec2 ndc = v_Project.xy / v_Project.z;
    ray.photo = v_Photo.zw + vividPhotoOffset(ndc - v_Photo.xy, dx, dy, determinant);
    vec3 vertical = vividProjectFog(mul(vec4(0.0, 1.0, 0.0, 0.0), g_ModelViewProjectionMatrix));
    vec2 projected = vividPhotoOffset(ndc * vertical.z - vertical.xy, dx, dy, determinant);
    ray.heightUV = vec3(projected, vertical.z);
#if PHOTO_DEPTH_CLIP
    float depth = 1.0 / (1.0 + texSample2DLod(g_Texture1, ray.photo, 0.0).r);
    vividTrim(interval, depth - v_Project.z, depth);
#endif
    float detail = texSample2DLod(g_Texture2, ray.photo, 0.0).r;
    return u_FogRelief * clamp((255.0 * detail - 128.0) / 127.0, -1.0, 1.0);
}

void main() {
    vec3 dx = ddx(v_Anchor);
    vec3 dy = ddy(v_Anchor);
    vec4 sx = ddx(v_Surface);
    vec4 sy = ddy(v_Surface);
    float det = vividDet(dx.xy, dy.xy);
    if (det == 0.0) discard;

    // Reconstruct the affine field on the base of the prism from the
    // projected triangle. The front and back faces can use different anchors.
    vec4 du = (dy.y * sx - dx.y * sy) / det;
    vec4 dv = (dx.x * sy - dy.x * sx) / det;
    vec2 slope = vec2(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x) / det;
    vec2 back = v_Back.xy - v_Anchor.xy;
    vec2 travel = v_Observer.xy - v_Back.xy;
    vec4 field = v_Surface + du * back.x + dv * back.y;
    vec4 dField = du * travel.x + dv * travel.y;
    vec4 atEye = field + dField;
    vec2 dH = v_Observer.zw - v_Back.zw;
    vec2 eyeH = v_Back.zw + dH;
    float lift = v_Anchor.z + dot(back, slope);
    vec2 span = vec2(0.0, vividPrismLimit(lift, lift + dot(travel, slope)));
    VividFogRay ray;
    float relief = vividPhotoProjection(ray, span);
    vividTrim(span, v_Back.z - relief * v_Back.w, eyeH.x - relief * eyeH.y);
    vividTrim(span, field.z - 1e-6, atEye.z - 1e-6);
    vividTrim(span, field.y, atEye.y);
    vividTrim(span, field.z - field.y, atEye.z - atEye.y);
    float travelLength = (span.y - span.x) * length(v_Path);
    if (travelLength <= 0.0) discard;

    ray.origin = field + span.y * dField;
    ray.stepField = (span.x - span.y) * dField;
    ray.bounds = v_Back.zw + span.y * dH;
    ray.stepBounds = (span.x - span.y) * dH;
    ray.screenW = v_Project.z * vec2(1.0 - span.y, span.y - span.x);
    gl_FragColor = vividIntegrateFog(ray, travelLength);
}
