module blackbody_lut;

// Log10(T) LUT bounds matching src/physics/relativity_fp64.hpp
static const float kLog10TMin = 2.0; // 100 K
static const float kLog10TMax = 7.0; // 1e7 K

public struct BlackbodyXYZ {
    public float3 xyz;      // CIE 1931 2-deg linear radiance (Y == L_vis in cd/m^2)
    public float  L_vis;    // Photometric luminance in cd/m^2
    public float2 xy_cie;   // Normalized CIE chromaticity
};

// Sample 1024x1 RGBA32F blackbody LUT storing (x_cie, y_cie, z_cie, log2_L_vis)
public BlackbodyXYZ sampleBlackbodyLUT(Sampler2D<float4> lut, float temp_k) {
    BlackbodyXYZ out;
    if (temp_k < 100.0) {
        out.xyz    = float3(0.0, 0.0, 0.0);
        out.L_vis  = 0.0;
        out.xy_cie = float2(0.0, 0.0);
        return out;
    }

    float log10T = log10(clamp(temp_k, 100.0, 1.0e7));
    float u = (log10T - kLog10TMin) / (kLog10TMax - kLog10TMin);
    // Align texel centers for exact 1024-entry table sampling
    float u_tex = (u * 1023.0 + 0.5) / 1024.0;

    float4 s = lut.SampleLevel(float2(u_tex, 0.5), 0.0);
    float3 chrom = max(s.xyz, float3(0.0));
    float  L_vis = exp2(s.w);

    // Reconstruct CIE XYZ such that Y == L_vis (cd/m^2)
    float inv_y = (chrom.y > 1e-6) ? (L_vis / chrom.y) : 0.0;
    out.xyz    = chrom * inv_y;
    out.L_vis  = L_vis;
    out.xy_cie = chrom.xy;
    return out;
}
