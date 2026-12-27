#include "shadows/clip.h"
uniform sampler2D g_Texture0; // {"material":"albedo"}
uniform vec4 g_Color4;
varying vec3 v_Puppet;

void main() {
    vividShadowClip();
    float alpha = texSample2D(g_Texture0, v_Puppet.xy).a * g_Color4.a;
    clip(alpha * v_Puppet.z - 0.5);
    gl_FragColor = CAST4(1.0);
}
