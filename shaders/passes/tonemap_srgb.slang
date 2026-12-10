struct TonemapPC {
    uint  width;
    uint  height;
    float exposure;
    uint  mode; // 0 = linear XYZ -> sRGB Reinhard/AgX-lite preview
};

[[vk::binding(0, 0)]] Texture2D<float4> in_linear_xyz;
[[vk::binding(1, 0)]] RWTexture2D<float4> out_srgb;

[[vk::push_constant]] TonemapPC pc;

float3 xyzToLinearSrgb(float3 xyz) {
    // Standard IEC 61966-2-1 CIE XYZ (D65) -> linear sRGB matrix
    float r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    float g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    float b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return float3(r, g, b);
}

float linearToSrgbChannel(float c) {
    c = clamp(c, 0.0, 1.0);
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

// Wave64 full-screen post-processing kernel: 64x1x1 satisfies VUID-02757 (X multiple of 64)
// while swizzling threads into an 8x8 spatial tile for L0/L2 texture cache locality.
[shader("compute")]
[numthreads(64, 1, 1)]
void tonemapSrgbMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 8u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height) {
        return;
    }

    float3 xyz = in_linear_xyz.Load(int3(int(px.x), int(px.y), 0)).rgb;
    if (!all(isfinite(xyz))) {
        out_srgb[px] = float4(1.0, 0.0, 1.0, 1.0); // Magenta sentinel if NaN/Inf ever leaked
        return;
    }

    float3 lin = max(xyzToLinearSrgb(xyz) * pc.exposure, float3(0.0));
    // Smooth filmic shoulder for Milestone 1 contact sheet preview (Milestone 4 adds ACES RGC + AgX / ACES 2.0)
    float3 mapped = lin / (lin + float3(1.0));
    float3 srgb   = float3(
        linearToSrgbChannel(mapped.r),
        linearToSrgbChannel(mapped.g),
        linearToSrgbChannel(mapped.b)
    );
    out_srgb[px] = float4(srgb, 1.0);
}
