uniform vec4 g_BackgroundColor; // {"default":"0 0.235294118 0.756862745 1","material":"backgroundcolor"}
uniform vec3 g_LogoColor1; // {"default":"0.262745098 0.701960784 1","material":"logocolor1","type":"color"}
uniform vec3 g_LogoColor2; // {"default":"1 1 1","material":"logocolor2","type":"color"}
uniform float g_Alpha;
varying vec2 v_Uv;
varying vec2 v_Axis;

float vividSoftBox(vec2 local, vec2 halfSize, float rounding) {
    vec2 q = abs(local) - halfSize + rounding;
    float edge = min(0.0, max(q.x, q.y));
    return edge + length(max(q, 0.0)) - rounding;
}

float vividHousing(vec2 p, float r) {
    vec2 center = vec2(1.0, -1.0);
    vec2 a = p - 36.583 * center;
    vec2 b = p - 38.063 * center;
    float outside = vividSoftBox(a, CAST2(138.792), a.x < 0.0 && a.y >= 0.0 ? 102.209 : 48.561);
    float hole = vividSoftBox(b, CAST2(110.673), b.x < 0.0 && b.y >= 0.0 ? 72.610 : 21.922);
    float slit = min(-p.x, min(p.y + 124.125, -p.y));
    float shell = max(max(outside, -hole), slit);
    float arc = max(r - 102.209, 72.610 - r);
    return min(shell, max(arc, max(p.x, -p.y - 49.587)));
}

float vividCogLimit(vec2 p) {
    float cut = max(p.x + 0.5, -p.y - 50.5);
    return min(cut, 80.0 - p.y);
}

vec2 vividCogs(vec2 p) {
    vec2 q = vec2(dot(p, v_Axis), dot(p, vec2(-v_Axis.y, v_Axis.x)));
    vec2 edges = CAST2(1e3);
    [unroll]
    for (int i = 0; i < 5; i++) {
        vec2 shift = vec2(105.5, 0.0);
        vec2 size = vec2(20.4, 25.16);
        edges = min(edges, vec2(vividSoftBox(q + shift, size, 7.27),
                                vividSoftBox(q - shift, size, 7.27)));
        q = (q.xx + vec2(-q.y, q.y)) * 0.70710678119;
    }
    vec2 cuts = vec2(vividCogLimit(p - vec2(1.34, 0.913)),
                     vividCogLimit(-p / 0.98192) * 0.98192);
    return max(edges, cuts);
}

vec4 vividPaintEdge(vec4 under, vec3 ink, float edge) {
    float a = saturate(0.5 - edge / max(fwidth(edge), 0.0001));
    return vec4(ink, 1.0) * a + under * (1.0 - a);
}

void main() {
    vec2 p = (v_Uv - 0.5) * (500.0 / 1.21);
    float r = length(p);
    vec2 gears = vividCogs(p);
    vec4 paint = vec4(g_BackgroundColor.rgb, 1.0) * saturate(g_BackgroundColor.a);
    paint = vividPaintEdge(paint, g_LogoColor1, gears.x);
    paint = vividPaintEdge(paint, g_LogoColor2, gears.y);
    paint = vividPaintEdge(paint, g_LogoColor1, vividHousing(p, r));
    paint = vividPaintEdge(paint, g_LogoColor2, vividHousing(-p, r));
    paint = vividPaintEdge(paint, g_LogoColor2, r - 40.453);
    gl_FragColor = vec4(paint.rgb / max(1e-6, paint.a), g_Alpha * paint.a);
}
