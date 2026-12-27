// [COMBO] {"combo":"BACKGROUND","default":1}
#include "common.h"
uniform sampler2D g_Texture0;
uniform vec2 g_Center; // {"material":"center","default":"0.5 0.5"}
uniform float g_Size; // {"material":"size","default":1}
uniform float g_Scale; // {"material":"distortion","default":1}
varying vec2 v_Uv;

void main() {
    vec2 ray = (v_Uv - g_Center) * 2.0 / g_Size;
    float aperture = sin(89.0 * (M_PI / 180.0));
    bool lens = length(ray) < 2.0 - aperture;
    vec2 projected = v_Uv;
    if (lens) {
        float planar = length(ray * aperture);
        float angle = atan2(planar, sqrt(1.0 - planar * planar)) / M_PI;
        float bearing = atan2(ray.y, ray.x);
        vec2 rayProjection = vec2(angle * cos(bearing), angle * sin(bearing));
        projected = g_Center + rayProjection * g_Size;
    }
    vec4 result = texSample2D(g_Texture0, mix(v_Uv, projected, g_Scale));
#if !BACKGROUND
    if (!lens) result.a = 0.0;
#endif
    gl_FragColor = result;
}
