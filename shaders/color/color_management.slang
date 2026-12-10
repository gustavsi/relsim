module color_management;

// ============================================================================
// Normative CIE XYZ / ACES2065-1 (AP0) / ACEScg (AP1) / Rec.2020 / sRGB Matrices
// ============================================================================
public float3 xyzToAcesAp1(float3 xyz) {
    return float3(
         1.6410233797 * xyz.x - 0.3248032942 * xyz.y - 0.2364246952 * xyz.z,
        -0.6636628587 * xyz.x + 1.6153315917 * xyz.y + 0.0167563477 * xyz.z,
         0.0117218943 * xyz.x - 0.0082844420 * xyz.y + 0.9883948585 * xyz.z
    );
}

public float3 acesAp1ToXyz(float3 ap1) {
    return float3(
        0.6624541811 * ap1.x + 0.1340042065 * ap1.y + 0.1561876870 * ap1.z,
        0.2722287168 * ap1.x + 0.6740817658 * ap1.y + 0.0536895174 * ap1.z,
       -0.0055746495 * ap1.x + 0.0040607335 * ap1.y + 1.0103391003 * ap1.z
    );
}

public float3 acesAp1ToRec2020(float3 ap1) {
    return float3(
        0.9748949779 * ap1.x + 0.0195991086 * ap1.y + 0.0055059134 * ap1.z,
        0.0021795628 * ap1.x + 0.9955354689 * ap1.y + 0.0022849683 * ap1.z,
        0.0047972397 * ap1.x + 0.0245320166 * ap1.y + 0.9706707437 * ap1.z
    );
}

public float3 acesAp1ToLinearSrgb(float3 ap1) {
    return float3(
         1.7050509927 * ap1.x - 0.6217921207 * ap1.y - 0.0832588720 * ap1.z,
        -0.1302564175 * ap1.x + 1.1408047366 * ap1.y - 0.0105483191 * ap1.z,
        -0.0240033568 * ap1.x - 0.1289689761 * ap1.y + 1.1529723329 * ap1.z
    );
}

public float3 rec2020ToLinearSrgb(float3 r2020) {
    return float3(
         1.6604910021 * r2020.x - 0.5876411388 * r2020.y - 0.0728498633 * r2020.z,
        -0.1245504745 * r2020.x + 1.1328998971 * r2020.y - 0.0083494226 * r2020.z,
        -0.0181507634 * r2020.x - 0.1005788980 * r2020.y + 1.1187296614 * r2020.z
    );
}

public float3 xyzToLinearSrgb(float3 xyz) {
    return float3(
         3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
        -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
         0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z
    );
}

public float3 xyzToLinearRec2020(float3 xyz) {
    return float3(
         1.7166511880 * xyz.x - 0.3556707838 * xyz.y - 0.2533662814 * xyz.z,
        -0.6666843518 * xyz.x + 1.6164812366 * xyz.y + 0.0157685458 * xyz.z,
         0.0176398574 * xyz.x - 0.0427706133 * xyz.y + 0.9421031212 * xyz.z
    );
}

// ============================================================================
// 1. ACES Reference Gamut Compression (S-2021-004) with Expanded Cyan (l_cyan = 1.400)
//    Accommodates [O III] 500.7 nm nebulae and 20,000-40,000 K blueshifted blackbodies.
// ============================================================================
public float3 acesRgcExpandedCyan(float3 ap1) {
    float ach = max(max(ap1.r, ap1.g), ap1.b);
    if (ach <= 1e-6) {
        return max(ap1, float3(0.0));
    }

    float3 d = (float3(ach) - ap1) / ach;

    // Normative thresholds t = [0.815, 0.803, 0.880], power p = 1.2,
    // Expanded cyan limit l = [1.400, 1.265, 1.312] -> exact scales s:
    const float3 t = float3(0.815, 0.803, 0.880);
    const float3 s = float3(0.235433, 0.285590, 0.146821);
    const float  p = 1.2;
    const float  inv_p = 1.0 / 1.2;

    float3 dc = d;
    if (d.r > t.r) {
        float x = (d.r - t.r) / s.r;
        dc.r = t.r + (d.r - t.r) / pow(1.0 + pow(x, p), inv_p);
    }
    if (d.g > t.g) {
        float x = (d.g - t.g) / s.g;
        dc.g = t.g + (d.g - t.g) / pow(1.0 + pow(x, p), inv_p);
    }
    if (d.b > t.b) {
        float x = (d.b - t.b) / s.b;
        dc.b = t.b + (d.b - t.b) / pow(1.0 + pow(x, p), inv_p);
    }

    return max(float3(ach) - dc * ach, float3(0.0));
}

// ============================================================================
// 2. AgX Image Formation (Rec.2020 linear inset -> log2 -> sigmoid -> outset)
// ============================================================================
float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

public float3 applyAgX_FromAP1(float3 ap1, bool target_rec2020) {
    // Protect against negative values before AgX inset matrix
    float3 r2020 = max(acesAp1ToRec2020(ap1), float3(2e-10));

    // AgX inset matrix in linear Rec.2020 (rotates bright primaries smoothly toward achromatic)
    float3 inset = float3(
        0.8566271533 * r2020.r + 0.1373189729 * r2020.g + 0.1118982130 * r2020.b,
        0.0951212405 * r2020.r + 0.7612419906 * r2020.g + 0.0767994186 * r2020.b,
        0.0482516062 * r2020.r + 0.1014390365 * r2020.g + 0.8113023684 * r2020.b
    );

    // Log2 encoding over [-12.47393, +4.026069] (16.5 stops)
    const float min_ev = -12.47393;
    const float max_ev =   4.026069;
    float3 log_c = clamp((log2(max(inset, float3(2e-10))) - min_ev) / (max_ev - min_ev), 0.0, 1.0);

    // Smooth AgX sigmoid tone curve
    float3 shaped = clamp(agxDefaultContrastApprox(log_c), 0.0, 1.0);

    // AgX outset matrix (restores display-referred saturation cleanly)
    float3 out_enc = float3(
         1.1271005818 * shaped.r - 0.1413297635 * shaped.g - 0.1413297635 * shaped.b,
        -0.1106066431 * shaped.r + 1.1578237022 * shaped.g - 0.1106066431 * shaped.b,
        -0.0164939387 * shaped.r - 0.0164939387 * shaped.g + 1.2519364066 * shaped.b
    );

    // Linearize AgX display-encoded (~2.2 gamma) to display-linear Rec.2020 / sRGB
    float3 disp_lin_r2020 = pow(clamp(out_enc, 0.0, 1.0), float3(2.2));
    return target_rec2020 ? disp_lin_r2020 : clamp(rec2020ToLinearSrgb(disp_lin_r2020), 0.0, 1.0);
}

// ============================================================================
// 3. ACES 2.0 Output Transform (Hellwig 2022 JMh + 362-Entry Gamut Cusp LUT)
//    NOTE: Standalone ACES RGC MUST NEVER be applied before ACES 2.0!
// ============================================================================
float3 xyzToCam16Rgb(float3 xyz) {
    return float3(
         0.401288 * xyz.x + 0.650173 * xyz.y - 0.051461 * xyz.z,
        -0.250268 * xyz.x + 1.204414 * xyz.y + 0.045854 * xyz.z,
        -0.002079 * xyz.x + 0.048952 * xyz.y + 0.953127 * xyz.z
    );
}

float3 cam16RgbToXyz(float3 rgb) {
    return float3(
         1.86206786 * rgb.x - 1.01125463 * rgb.y + 0.14918677 * rgb.z,
         0.38752654 * rgb.x + 0.62144744 * rgb.y - 0.00897398 * rgb.z,
        -0.01584150 * rgb.x - 0.03412294 * rgb.y + 1.04996444 * rgb.z
    );
}

float hellwigForwardN(float c) {
    float x = pow(max(c, 0.0) * 0.01, 0.42);
    return (400.0 * x) / (27.13 + x);
}

float hellwigInverseN(float fa) {
    float f = clamp(fa, 0.0, 399.0);
    return 100.0 * pow((27.13 * f) / max(400.0 - f, 1e-4), 1.0 / 0.42);
}

public float3 applyAces2OutputTransform(float3 ap1,
                                        float peak_luminance_nits,
                                        bool target_rec2020,
                                        Sampler2D<float2> gamut_cusp_lut_362) {
    // 1. Convert AP1 -> CIE XYZ (scaled to reference 100 nits white)
    float3 xyz = max(acesAp1ToXyz(ap1), float3(0.0)) * 100.0;

    // 2. Forward Hellwig 2022 JMh
    float3 rgb_c = xyzToCam16Rgb(xyz);
    float3 rgb_a = float3(hellwigForwardN(rgb_c.r), hellwigForwardN(rgb_c.g), hellwigForwardN(rgb_c.b));

    float a = rgb_a.r - (12.0 / 11.0) * rgb_a.g + (1.0 / 11.0) * rgb_a.b;
    float b = (1.0 / 9.0) * (rgb_a.r + rgb_a.g - 2.0 * rgb_a.b);
    float A = 2.0 * rgb_a.r + rgb_a.g + 0.05 * rgb_a.b;

    const float A_w = 2.0 * hellwigForwardN(95.047) + hellwigForwardN(100.0) + 0.05 * hellwigForwardN(108.883);
    float J = 100.0 * pow(max(A / max(A_w, 1e-5), 0.0), 0.69);
    float M = 43.0 * sqrt(max(a * a + b * b, 0.0));
    float h = degrees(atan2(b, a));
    if (h < 0.0) h += 360.0;

    // 3. Peak-luminance parameterized smooth tone scale (SDR 100 nits / HDR 1000+ nits)
    float peak_ratio = max(peak_luminance_nits / 100.0, 1.0);
    float J_norm = J / 100.0;
    float J_max  = 100.0 * pow(peak_ratio, 0.34);
    float J_ts   = J_max * (J_norm / (J_norm + 0.65 * pow(peak_ratio, -0.18)));

    // 4. Luminance-adaptive chroma compression + 362-entry gamut cusp boundary LUT mapping
    float u_hue = (clamp(h, 0.0, 360.0) + 0.5) / 362.0;
    float2 cusp = gamut_cusp_lut_362.SampleLevel(float2(u_hue, 0.5), 0.0); // (J_cusp, M_cusp)
    float J_cusp = max(cusp.x, 1.0);
    float M_cusp = max(cusp.y, 1.0);

    // Gamut boundary M_limit(J_ts) along triangular cusp hull
    float m_bound = (J_ts <= J_cusp)
        ? (M_cusp * (J_ts / J_cusp))
        : (M_cusp * max((J_max - J_ts) / max(J_max - J_cusp, 1.0), 0.0));
    m_bound = max(m_bound, 0.5);

    // Smooth hyperbolic chroma compression inside target gamut boundary
    float M_mapped = (M * m_bound) / (M + m_bound);

    // 5. Inverse Hellwig 2022 JMh -> CIE XYZ -> target display-linear RGB
    float A_out = A_w * pow(max(J_ts / 100.0, 0.0), 1.0 / 0.69);
    float h_rad = radians(h);
    float a_out = (M_mapped / 43.0) * cos(h_rad);
    float b_out = (M_mapped / 43.0) * sin(h_rad);

    float ra_out = (460.0 * A_out + 451.0 * a_out + 288.0 * b_out) / 1403.0;
    float ga_out = (460.0 * A_out - 891.0 * a_out - 261.0 * b_out) / 1403.0;
    float ba_out = (460.0 * A_out - 220.0 * a_out - 6300.0 * b_out) / 1403.0;

    float3 rgb_c_out = float3(hellwigInverseN(ra_out), hellwigInverseN(ga_out), hellwigInverseN(ba_out));
    float3 xyz_out   = cam16RgbToXyz(rgb_c_out) * (0.01 / peak_ratio);

    float3 disp_lin = target_rec2020 ? xyzToLinearRec2020(xyz_out) : xyzToLinearSrgb(xyz_out);
    return clamp(disp_lin, 0.0, 1.0);
}

// ============================================================================
// 4. Display Transfer Functions (sRGB IEC 61966-2-1 & HDR10 SMPTE ST2084 PQ)
// ============================================================================
public float3 linearToSrgb(float3 c) {
    c = clamp(c, 0.0, 1.0);
    float3 lo = 12.92 * c;
    float3 hi = 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055;
    return float3(
        c.r <= 0.0031308 ? lo.r : hi.r,
        c.g <= 0.0031308 ? lo.g : hi.g,
        c.b <= 0.0031308 ? lo.b : hi.b
    );
}

public float3 linearNitsToPQ(float3 nits) {
    // SMPTE ST 2084 PQ OETF (input in cd/m^2, normalized to 10,000 nits)
    float3 Y = clamp(nits / 10000.0, 0.0, 1.0);
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    float3 Ym1 = pow(Y, float3(m1));
    return pow((c1 + c2 * Ym1) / (1.0 + c3 * Ym1), float3(m2));
}
