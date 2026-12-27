// [COMBO] {"combo":"AUDIOPROCESSING","default":0}
#if AUDIOPROCESSING
uniform float g_AudioSpectrum16Left[16];
uniform float g_AudioSpectrum16Right[16];
uniform float g_AudioFrequencyMin; // {"material":"frequencymin","default":0}
uniform float g_AudioFrequencyMax; // {"material":"frequencymax","default":1}
uniform float g_AudioPower; // {"material":"audioexponent","default":1}
uniform float g_AudioMultiply; // {"material":"audioamount","default":1}
varying float v_Response;

float vividBandAmplitude(vec2 bounds) {
    float sum = 0.0;
    for (int i = max(0, int(g_AudioFrequencyMin)); i <= min(15, int(g_AudioFrequencyMax)); ++i) {
#if AUDIOPROCESSING == 1 || AUDIOPROCESSING == 3
        sum += g_AudioSpectrum16Left[i];
#endif
#if AUDIOPROCESSING == 2 || AUDIOPROCESSING == 3
        sum += g_AudioSpectrum16Right[i];
#endif
    }
    float count = g_AudioFrequencyMax - g_AudioFrequencyMin + 1.0;
#if AUDIOPROCESSING == 3
    count *= 2.0;
#endif
    float amplitude = smoothstep(bounds.x, bounds.y, sum / count);
    return saturate(pow(amplitude, g_AudioPower)) * g_AudioMultiply;
}
#endif
