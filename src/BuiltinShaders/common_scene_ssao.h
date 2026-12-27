#ifndef VIVID_AMBIENT_VISIBILITY_INCLUDED
#define VIVID_AMBIENT_VISIBILITY_INCLUDED
#if LIGHTING && SCENESSAO
uniform sampler2D g_TextureSSAO;
uniform vec2 g_TexelSize;
uniform vec4 g_TextureSSAOTexel;

// Compare the sample depths with the plane of the current surface. A
// half-pixel uncertainty in both axes allows for multisampled pixel centers.
vec4 vividDepthConfidence(vec4 encoded, float reciprocalW, vec2 offset, vec2 span) {
    vec2 gradient = vec2(ddx(reciprocalW), ddy(reciprocalW));
#if GLSL
    gradient.y = -gradient.y;
#endif
    float tolerance = (abs(gradient.x) + abs(gradient.y)) * 0.5;
    float origin = reciprocalW - dot(offset, gradient);
    vec2 slope = span * gradient;
    vec4 plane = origin + vec4(0.0, slope, slope.x + slope.y);
    vec4 depth = encoded * encoded;
    vec4 discrepancy = abs(plane * depth - 1.0) - tolerance * depth;
    return saturate(2.0 - discrepancy * 1000.0);
}

float SampleSceneAmbientVisibility(vec3 clip) {
    vec2 size = g_TextureSSAOTexel.xy;
    if (size.x == 0.0) return 1.0;
    vec2 spacing = g_TextureSSAOTexel.zw;
    vec2 pixel = ClipSpaceToScreenSpace(clip) / g_TexelSize - 0.5;
    // The occlusion grid is sampled at integer pixel centers, even if
    // the ratio between render target sizes is fractional.
    vec2 cell = ceil((floor(pixel) + 0.5) / spacing) - 1.0;
    cell = clamp(cell, vec2(0.0, 0.0), size - 2.0);
    vec2 first = floor(spacing * cell + 0.5);
    vec2 span = floor(spacing * (cell + 1.0) + 0.5) - first;
    vec2 offset = pixel - first;
    vec2 t = saturate(offset / span);
    vec2 unit = 1.0 / size;
    vec2 at = (cell + 0.5) * unit;
    vec2 a = texSample2DLod(g_TextureSSAO, at, 0.0).rg;
    vec2 b = texSample2DLod(g_TextureSSAO, at + vec2(unit.x, 0.0), 0.0).rg;
    vec2 c = texSample2DLod(g_TextureSSAO, at + vec2(0.0, unit.y), 0.0).rg;
    vec2 d = texSample2DLod(g_TextureSSAO, at + unit, 0.0).rg;
    vec2 u = vec2(1.0 - t.x, t.x);
    vec2 v = vec2(1.0 - t.y, t.y);
    vec4 coeff = u.xyxy * v.xxyy;
    coeff *= vividDepthConfidence(vec4(a.y, b.y, c.y, d.y), 1.0 / clip.z, offset, span);
    float total = dot(coeff, CAST4(1.0));
    return total > 0.0 ? dot(coeff, vec4(a.x, b.x, c.x, d.x)) / total : 1.0;
}

vec3 SceneAmbientLightLoss(vec3 clip, vec3 direct, vec3 fill, float gain) {
    float ao = SampleSceneAmbientVisibility(clip);
#if HDR
    vec3 unshaded = saturate(direct + fill);
    vec3 shaded = saturate(direct + fill * ao);
    return gain * (unshaded - shaded);
#else
    return (1.0 - ao) * fill;
#endif
}
#endif
#endif
