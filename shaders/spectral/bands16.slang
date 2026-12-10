module bands16;

// 16 logarithmic spectral bands from 100 nm to 4000 nm:
//   r = (4000 / 100)^(1/16) = 1.25929909, Delta ln(lambda) = 0.23055495 nats/band
//   Any Doppler factor D shifts band index linearly: Delta_b = ln(D) / 0.23055495
public static const float kBandLambdaMinNm = 100.0;
public static const float kBandDlnLambda   = 0.23055495;
public static const float kInvBandDln      = 1.0 / 0.23055495;

// Wyman, Sloan & Shirley (2013) multi-lobe piecewise Gaussian CIE 1931 2-deg CMFs
public float3 cie1931WymanSloanShirley(float wave_nm) {
    float tx1 = (wave_nm - 442.0) * ((wave_nm < 442.0) ? 0.0624 : 0.0374);
    float tx2 = (wave_nm - 599.8) * ((wave_nm < 599.8) ? 0.0264 : 0.0323);
    float tx3 = (wave_nm - 501.1) * ((wave_nm < 501.1) ? 0.0490 : 0.0382);
    float x   = 0.362 * exp(-0.5 * tx1 * tx1) + 1.056 * exp(-0.5 * tx2 * tx2) - 0.065 * exp(-0.5 * tx3 * tx3);

    float ty1 = (wave_nm - 568.8) * ((wave_nm < 568.8) ? 0.0213 : 0.0247);
    float ty2 = (wave_nm - 530.9) * ((wave_nm < 530.9) ? 0.0613 : 0.0322);
    float y   = 0.821 * exp(-0.5 * ty1 * ty1) + 0.286 * exp(-0.5 * ty2 * ty2);

    float tz1 = (wave_nm - 437.0) * ((wave_nm < 437.0) ? 0.0845 : 0.0278);
    float tz2 = (wave_nm - 459.0) * ((wave_nm < 459.0) ? 0.0385 : 0.0725);
    float z   = 1.217 * exp(-0.5 * tz1 * tz1) + 0.681 * exp(-0.5 * tz2 * tz2);

    return max(float3(x, y, z), float3(0.0));
}

// Register-lean band lookup (avoids allocating a 16-element VGPR array on RDNA 4)
float getBandValue(float4 b03, float4 b47, float4 b811, float4 b1215, int idx) {
    float4 vec = (idx < 4) ? b03 : ((idx < 8) ? b47 : ((idx < 12) ? b811 : b1215));
    int lane = idx & 3;
    return (lane == 0) ? vec.x : ((lane == 1) ? vec.y : ((lane == 2) ? vec.z : vec.w));
}

public float sampleSpectrum16(float4 b03, float4 b47, float4 b811, float4 b1215, float b) {
    if (b < -0.5 || b > 15.5) {
        return 0.0;
    }
    float bc = clamp(b, 0.0, 15.0);
    int   i0 = int(floor(bc));
    int   i1 = min(i0 + 1, 15);
    float t  = bc - float(i0);
    return lerp(getBandValue(b03, b47, b811, b1215, i0),
                getBandValue(b03, b47, b811, b1215, i1), t);
}

// Doppler-shift a 16-band rest spectrum by Delta_b = ln(D_total)/0.23055 and integrate to CIE XYZ.
public float3 integrateShifted16BandToXYZ(float4 b03, float4 b47, float4 b811, float4 b1215,
                                          float doppler_total, bool apply_d4_beaming) {
    const float delta_b    = log(max(doppler_total, 1e-6)) * kInvBandDln;
    const float norm_scale = 0.4640; // 8-point quadrature across 400..750 nm (50 nm steps)

    float3 xyz = float3(0.0);
    for (int i = 0; i < 8; ++i) {
        float w_obs  = 400.0 + float(i) * 50.0;
        float b_obs  = log(w_obs / kBandLambdaMinNm) * kInvBandDln - 0.5;
        float val    = sampleSpectrum16(b03, b47, b811, b1215, b_obs + delta_b);
        xyz += val * cie1931WymanSloanShirley(w_obs) * norm_scale;
    }

    if (apply_d4_beaming) {
        float d2 = doppler_total * doppler_total;
        xyz *= min(d2 * d2, 1.0e12);
    }
    return max(xyz, float3(0.0));
}

public void fetchMaterial16(Texture2D<float4> mat_table, uint mat_id,
                            out float4 b03, out float4 b47, out float4 b811, out float4 b1215) {
    int x = int(mat_id & 63u);
    b03   = mat_table.Load(int3(x, 0, 0));
    b47   = mat_table.Load(int3(x, 1, 0));
    b811  = mat_table.Load(int3(x, 2, 0));
    b1215 = mat_table.Load(int3(x, 3, 0));
}

public float3 evaluateAtmosphere16Band(Sampler2D<float4> atmo_lut[4],
                                       float mu_view,
                                       float mu_sun,
                                       float doppler_total) {
    float2 uv = float2(clamp(mu_view * 0.5 + 0.5, 0.004, 0.996),
                       clamp(mu_sun  * 0.5 + 0.5, 0.004, 0.996));
    float4 b03   = atmo_lut[0].SampleLevel(uv, 0.0);
    float4 b47   = atmo_lut[1].SampleLevel(uv, 0.0);
    float4 b811  = atmo_lut[2].SampleLevel(uv, 0.0);
    float4 b1215 = atmo_lut[3].SampleLevel(uv, 0.0);
    return integrateShifted16BandToXYZ(b03, b47, b811, b1215, doppler_total, true);
}
