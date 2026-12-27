#ifndef VIVID_SCATTERING_INCLUDED
#define VIVID_SCATTERING_INCLUDED
#define VOLUMETRICS_SCATTERING_NORMALIZATION 0.25
float CalculateVolumetricsScattering(float density, float distanceInRadii) {
    float transmission = exp(-density * distanceInRadii);
    return VOLUMETRICS_SCATTERING_NORMALIZATION * (1.0 - transmission);
}
#endif
