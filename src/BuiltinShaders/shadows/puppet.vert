// [COMBO] {"combo":"SKINNING"}
// [COMBO] {"combo":"MORPHING"}
// [COMBO] {"combo":"MORPHING_MODIFIERS"}
// [COMBO] {"combo":"BONECOUNT"}
// [COMBO] {"combo":"SKINNING_ALPHA"}
// [COMBO] {"combo":"PUPPET_VIRTUAL_DEPTH"}
// [COMBO] {"combo":"SPRITESHEET"}
#include "models/puppet.h"
#include "shadows/project.h"
uniform mat4 g_ModelMatrix;
varying vec3 v_Puppet;

void main() {
    float alpha;
    vec3 pose = vividPuppetPose(vividPuppetOrigin(), alpha);
    v_Puppet = vec3(vividPuppetUv(a_TexCoord), alpha);
    vec4 world = mul(vec4(vividPuppetShadow(pose), 1.0), g_ModelMatrix);
    vividPlaceShadow(world);
}
