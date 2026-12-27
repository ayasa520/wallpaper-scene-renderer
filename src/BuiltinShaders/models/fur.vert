// [COMBO] {"combo":"INSTANCECOUNT","default":13}
#define VIVID_FUR 1
#include "common_normal.h"
#include "base/model_vertex_v1.h"
in uint gl_InstanceID;
uniform sampler2D g_Texture0;
uniform float g_FurDistance; // {"default":1,"material":"furdistance"}
uniform float g_FurFlow; // {"default":10,"material":"furflow"}
#if NORMALMAP
uniform sampler2D g_Texture1;
#endif

vec3 vividFurVertex(vec3 local, vec3 n, vec2 uv, out float shell) {
    float height = texSample2DLod(g_Texture0, uv, 0.0).a;
    float t = float(gl_InstanceID) / max(1.0, float(INSTANCECOUNT) - 1.0);
    shell = (1.0 - exp2(-3.0 * t)) * (8.0 / 7.0);
    local += n * shell * g_FurDistance * height;
#if NORMALMAP
    vec2 aim = DecompressNormalXY(texSample2DLod(g_Texture1, uv, 3.0));
    vec3 flow = mul(vec3(aim, 0.0), BuildTangentSpace(n, a_Tangent4));
    local += flow * shell * shell * g_FurFlow * g_FurDistance * height * sin(t * 3.14 * 0.5);
#endif
    return local;
}

#include "models/mesh.h"
