struct VividFogRay {
    vec4 origin;
    vec4 stepField;
    vec2 bounds;
    vec2 stepBounds;
    vec2 screenW;
    vec2 photo;
    vec3 heightUV;
    bool projected;
};

float vividFogDepth(float tau) {
    return tau < 0.001 ? tau * (1.0 - tau * 0.5) : 1.0 - exp(-tau);
}

float vividFogHeight(float density) {
    return pow(saturate(density), 3.0);
}

float vividAltitude(VividFogRay ray, float t) {
    vec2 limits = ray.bounds + t * ray.stepBounds;
    float height = vividFogHeight(vividFogMap(ray.origin.xyz + t * ray.stepField.xyz));
    return limits.y * height - limits.x;
}

// Split the integration grid where the line of sight crosses the top of
// the density field. Keep the same sample budget on either side of it.
float vividSurfaceCut(VividFogRay ray) {
    float a = 0.0;
    float b = 1.0;
    float f = vividAltitude(ray, a);
    float g = vividAltitude(ray, b);
    if (f * g >= 0.0) return 1.0;
    HINT_LOOP
    for (int i = 0; i < 13; ++i) {
        float mid = (a + b) * 0.5;
        float value = vividAltitude(ray, mid);
        if ((f < 0.0) == (value < 0.0)) {
            a = mid;
            f = value;
        } else {
            b = mid;
            g = value;
        }
    }
    float cut = mix(a, b, f / (f - g));
    return cut > 0.0 && cut < 1.0 ? cut : 1.0;
}

float vividIntegratedRamp(float x) {
    float r = saturate(x);
    return r * r * r * (1.0 - r * 0.5) + max(0.0, x - 1.0);
}

float vividVolumeWeight(vec4 field, vec2 h, vec2 slope, float dt) {
    float density = vividFogMap(field.xyz);
    float fraction = vividFogHeight(density);
    float altitude = h.y * fraction;
    float blur = max(1e-4, u_Feather * altitude);
    float x = (altitude - h.x) / blur;
    float radius = 0.5 * dt * abs(slope.y * fraction - slope.x) / blur;
    float weight;
    if (radius < 0.001) {
        weight = smoothstep(0.0, 1.0, x);
    } else {
        weight = (vividIntegratedRamp(x + radius) - vividIntegratedRamp(x - radius)) / (2.0 * radius);
    }
    return dt * density * weight * saturate(field.w);
}

vec2 vividLightOffset(VividFogRay ray, float t, float height) {
    float y = height * 0.65;
    float w = ray.screenW.x + t * ray.screenW.y - y * ray.heightUV.z;
    vec2 d = y * ray.heightUV.xy / max(w, 1e-6);
    return clamp(d, -ray.photo, 1.0 - ray.photo);
}

vec2 vividGroupLight(VividFogRay ray, vec3 moments, float optical) {
    float gain = 1.0;
    if (ray.projected) {
        vec2 uv = ray.photo + moments.yz / moments.x;
        float shade = texSample2DLod(g_Texture2, uv, 0.0).g;
        gain += (shade * 255.0 - 128.0) / 256.0;
    }
    float peak = min(1.0, max(u_FogColor.r, max(u_FogColor.g, u_FogColor.b)));
    float scale = max(1.0, peak * gain);
    float alpha = scale > 1.0 ? vividFogDepth(optical * scale) : moments.x;
    return vec2(alpha, gain / scale);
}

vec4 vividIntegrateFog(VividFogRay ray, float pathLength) {
    float cut = vividSurfaceCut(ray);
    int steps = cut < 1.0 ? 15 : 16;
    int boundary = 1;
    float scale = pathLength * u_Extinction * u_Brightness * u_Alpha;
    vec3 moments = CAST3(0.0);
    float sum = 0.0;
    float t = 0.0;
    vec2 total = CAST2(0.0);
    HINT_LOOP
    for (int i = 0; i < 16; ++i) {
        float tick = float(boundary) / float(steps);
        float next = min(cut, tick);
        float width = next - t;
        float mid = t + 0.5 * width;
        vec2 h = ray.bounds + mid * ray.stepBounds;
        float amount = vividVolumeWeight(ray.origin + mid * ray.stepField, h, ray.stepBounds, width);
        sum += amount;
        vec2 delta = vividLightOffset(ray, mid, h.x);
        moments += (1.0 - moments.x) * vividFogDepth(scale * amount) * vec3(1.0, delta);

        if (i % 3 == 2 || next >= 1.0) {
            if (moments.x > 0.0) {
                vec2 group = vividGroupLight(ray, moments, scale * sum);
                float visible = (1.0 - total.x) * group.x;
                total += visible * vec2(1.0, group.y);
            }
            moments = CAST3(0.0);
            sum = 0.0;
        }
        if (next >= 1.0) break;
        if (next == tick) ++boundary;
        if (next == cut) cut = 1.0;
        t = next;
    }
    float exposure = total.x > 0.0 ? total.y / total.x : 1.0;
    return vec4(u_FogColor * exposure, total.x);
}
