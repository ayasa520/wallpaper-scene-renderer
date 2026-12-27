vec4 vividMeshColor(out float tintMask) {
    vec4 rgba = texSample2D(g_Texture0, v_Uv);
#if VIVID_BILLBOARD && SPRITE
    rgba *= g_Color4;
#endif
#if VERTEXCOLOR
    rgba.a *= v_Ambient.a;
#endif
    tintMask = rgba.a;
#if TINTMASKALPHA && !VIVID_FOLIAGE && !VIVID_FUR
    float peak = max(rgba.r, max(rgba.g, rgba.b));
    rgba.rgb = mix(rgba.rgb, peak * g_TintColor, tintMask);
    rgba.a = 1.0;
#elif !VIVID_CHROMA
    rgba.rgb *= g_TintColor;
#endif
#if !VIVID_CHROMA && !VIVID_FUR
    rgba.a *= g_TintAlpha;
#endif
    return rgba;
}

#if LIGHTING || REFLECTION || VIVID_CHROMA
vec3 vividMeshNormal() {
#if NORMALMAP
    vec3 local = DecompressNormal(texSample2D(g_Texture1, v_Uv));
    return mul(local, mat3(v_Tangent, v_Bitangent, v_Normal));
#else
    return normalize(v_Normal);
#endif
}
#endif

#if LIGHTING
vec3 vividMeshLight(vec3 base, vec4 properties, vec3 normal, vec3 eye, float mask) {
    vec3 f0 = mix(CAST3(0.04), base, properties.x);
    vec3 specular = CAST3(1.0);
#if VIVID_CHROMA && TINTMASKALPHA
    specular = mix(specular, g_SpecularTint, mask);
#elif VIVID_CHROMA || VIVID_BILLBOARD
    specular = g_SpecularTint;
#endif
#if VIVID_GEN3
    return PerformLighting_Deprecated(v_World, base, normal, eye, specular, f0, properties.y, properties.x);
#else
    return PerformLighting_V1(v_World, base, normal, eye, specular, f0, properties.y, properties.x);
#endif
}
#endif

void main() {
    float mask;
    vec4 color = vividMeshColor(mask);
#if VIVID_BILLBOARD && PBRMASKS
    vec4 properties = vividSurface(v_MaskUv);
#else
    vec4 properties = vividSurface(v_Uv);
#endif
    float depth = length(v_EyeHeight.xyz);
#if LIGHTING || REFLECTION || VIVID_CHROMA
#if VIVID_BILLBOARD
    vec3 eye = v_EyeHeight.xyz / max(depth, 1e-6);
#else
    vec3 eye = v_EyeHeight.xyz / depth;
#endif
    vec3 n = vividMeshNormal();
#endif
#if VIVID_CHROMA
    color.rgb = vividAngleTint(color.rgb, dot(eye, n), mask);
#endif
#if VIVID_FUR
    vec3 strand = vividFurMask(v_Uv);
#if LIGHTING || REFLECTION
    n = vividStrandNormal(n, strand.b, color.a);
#endif
#endif

    vec3 direct = CAST3(0.0);
#if LIGHTING
    direct = vividMeshLight(color.rgb, properties, n, eye, mask);
#endif
#if EMISSIVE_MAP
    vec3 glow = g_EmissiveColor * color.rgb * (properties.w * g_EmissiveBrightness);
    direct = max(direct, glow);
#endif
#if VIVID_CHROMA
    direct = vividPigment(direct, n, eye, depth);
#endif
    vec3 ambient = color.rgb;
#if LIGHTING || VERTEXCOLOR
    ambient *= v_Ambient.rgb;
#endif
    color.rgb = CombineLighting(direct, ambient);
#if REFLECTION
    float reflection = g_Reflectivity * properties.z;
    color.rgb += ApplyReflection(MAKE_SAMPLER2D_ARGUMENT(g_Texture3), g_Texture3MipMapInfo,
                                 reflection, properties.y, properties.x, v_Projected, n, eye);
#endif
#if HDR
    color.rgb = vividOverbright(color.rgb * g_Brightness, properties.w);
#endif
#if VIVID_GEN3
#if NATIVEBLENDPREP == 2
    color.a = vividCoverage(color.a);
#endif
#else
#if LIGHTING && SCENESSAO
    color.rgb -= SceneAmbientLightLoss(v_Projected, direct, ambient, g_Brightness);
#endif
#if VIVID_FUR
    color = vividStrandColor(color, strand);
#endif
    color = vividEnvironment(color, depth, v_EyeHeight.w);
#if SOFTBLENDING
    color.a *= ComputeSoftBlend(v_Depth);
#endif
#if VIVID_FOLIAGE && FOLIAGEDEBUG
    color.rgb = v_Ambient.rgb;
#endif
    ApplyAlphaToCoverage(color.a);
    PrepareNativeBlending(color);
#endif
    gl_FragColor = color;
}
