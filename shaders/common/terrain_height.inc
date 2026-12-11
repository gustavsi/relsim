// Scalar height model shared by CPU flight contact and Slang ray intersection.
// Unit-sphere directions avoid longitudinal seams at the poles and date line.
float terrainSmoothstep(float a, float b, float x) {
    float t = min(1.0f, max(0.0f, (x - a) / (b - a)));
    return t * t * (3.0f - 2.0f * t);
}

float continentField(float x, float y, float z, float phase) {
    float bend = sin(4.1f * x - 2.2f * y + phase) + 0.65f * sin(5.7f * z + 3.1f * y);
    float shelf = 0.52f * sin(3.8f*x + 3.4f*z + 2.2f*bend + phase)
                + 0.33f * sin(7.6f*y - 4.1f*z + bend - phase)
                + 0.15f * sin(12.2f*x + 8.3f*y - 7.6f*z + 2.0f*bend);
    return shelf;
}

float reliefFraction(float x, float y, float z, float phase, float sea) {
    float shelf = continentField(x, y, z, phase);
    float land = min(1.0f, max(0.0f, (shelf - sea) * 1.8f));
    float fold = 42.0f*x - 35.0f*y + 57.0f*z + 5.0f*sin(9.0f*y + phase) + 3.0f*sin(15.0f*x - z);
    float ridge = 1.0f - abs(sin(fold));
    // Two slower continental bands create mountain ranges visible from orbit,
    // while the higher-frequency fold keeps the landing view detailed.
    float macro = 0.5f + 0.5f * sin(2.15f*x - 3.40f*y + 1.75f*z + phase);
    float range = 0.5f + 0.5f * sin(3.70f*z + 1.30f*x - phase * 0.7f);
    float mountains = terrainSmoothstep(0.55f, 0.82f, macro * 0.58f + range * 0.42f);
    float highland = terrainSmoothstep(0.66f, 0.92f, ridge * 0.62f + mountains * 0.38f);
    return land * (0.06f + 0.42f * mountains + 0.44f * ridge * ridge + 0.24f * highland);
}
