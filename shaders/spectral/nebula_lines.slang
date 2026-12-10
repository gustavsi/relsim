module nebula_lines;

import spectral.bands16;

// 10 astrophysical atomic emission lines spanning UV (121.6 nm) -> Optical -> SWIR (1875.1 nm):
//   w_high  weights: Ly-a, C IV, He II, [O III] 495.9, [O III] 500.7
//   w_front weights: [O II] 372.7, H-beta, H-alpha, [N II] 658.3, Pa-alpha
public float3 evaluateNebula10LinesXYZ(float ne2, float w_high, float w_front, float doppler_total) {
    if (ne2 <= 1e-6) {
        return float3(0.0);
    }

    const float lambda_emit[10] = {
        121.57,  // 0: H I Ly-alpha (FUV)
        154.90,  // 1: C IV (FUV)
        164.04,  // 2: He II (FUV)
        372.70,  // 3: [O II] (NUV)
        486.13,  // 4: H-beta (Optical)
        495.89,  // 5: [O III] (Optical)
        500.68,  // 6: [O III] (Optical, strong cyan)
        656.28,  // 7: H-alpha (Optical, strong red)
        658.35,  // 8: [N II] (Optical)
        1875.10  // 9: H I Pa-alpha (SWIR -> visible for D ~ 3..4)
    };

    const float inv_d = 1.0 / max(doppler_total, 1e-4);
    float3 xyz = float3(0.0);

    // Line relative emissivities modulated by high-excitation vs ionization-front channel
    float weights[10] = {
        1.40 * w_high,
        0.55 * w_high,
        0.45 * w_high,
        0.65 * w_front,
        0.42 * (0.5 * w_high + 0.5 * w_front),
        0.48 * w_high,
        1.45 * w_high,
        1.35 * w_front,
        0.52 * w_front,
        0.58 * w_front
    };

    [unroll]
    for (int i = 0; i < 10; ++i) {
        float lam_obs = lambda_emit[i] * inv_d;
        if (lam_obs >= 360.0 && lam_obs <= 830.0) {
            xyz += cie1931WymanSloanShirley(lam_obs) * weights[i];
        }
    }

    float d2 = doppler_total * doppler_total;
    float d4 = min(d2 * d2, 1.0e12);
    return max(xyz * (ne2 * d4), float3(0.0));
}
