uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture1Resolution;
uniform float g_Time;
uniform float u_speed; // {"material":"ui_editor_properties_speed","default":0.02}
uniform float u_scale; // {"material":"ui_editor_properties_granularity","default":2}
uniform float u_scaleX; // {"material":"ui_editor_properties_granularity_horizontal","default":0.5}
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
varying vec2 v_Wind;

void main() {
    float aspect = g_Texture0Resolution.x / g_Texture0Resolution.y;
    vec2 uv = a_TexCoord * vec2(aspect, 1.0);
    uv *= u_scale;
    v_Wind = vec2(uv.x * u_scaleX + g_Time * u_speed, uv.y);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
