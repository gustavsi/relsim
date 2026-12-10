import color.color_management;
import passes.bloom_common;

struct PostTonemapPC {
    uint  width;
    uint  height;
    float bloom_strength;
    float override_exposure;
    float peak_nits;
    uint  color_mode;         // 0 = ACES RGC (l_cyan=1.400) + AgX; 1 = ACES 2.0 (auto-disables RGC)
    uint  output_encoding;    // 0 = sRGB, 1 = HDR10 ST2084 PQ (Rec.2020), 2 = Extended Linear
    uint  enable_bloom;
    float bloom_uv_scale_x;   // active_width / kFftW (crops >=12.5% zero-padded guard band)
    float bloom_uv_scale_y;   // active_height / kFftH
};

[[vk::binding(0, 0)]] Texture2D<float4>               in_linear_xyz;
[[vk::binding(1, 0)]] Sampler2D<float4>               in_bloom_ap1;
[[vk::binding(2, 0)]] StructuredBuffer<ExposureState> exposure_buf;
[[vk::binding(3, 0)]] Sampler2D<float2>               aces2_cusp_lut_362;
[[vk::binding(4, 0)]] RWTexture2D<float4>             out_display;

[[vk::push_constant]] PostTonemapPC pc;

// Wave64 full-screen HDR image formation (8x8 swizzled tile, 64x1x1 satisfies VUID-02757)
[shader("compute")]
[numthreads(64, 1, 1)]
void postTonemapMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 8u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height) {
        return;
    }

    float exp_scale = (pc.override_exposure > 0.0) ? pc.override_exposure : exposure_buf[0].exposure_scale;
    if (!isfinite(exp_scale) || exp_scale <= 0.0) {
        exp_scale = 1.0;
    }

    float3 xyz = in_linear_xyz.Load(int3(int(px.x), int(px.y), 0)).rgb;
    // Strict NaN/Inf protection before color management
    float3 ap1 = all(isfinite(xyz)) ? max(xyzToAcesAp1(xyz) * exp_scale, float3(0.0)) : float3(0.0);

    // Combine pre-exposed linear scene with physical optical diffraction FFT bloom (aligned to active sub-rect)
    if (pc.enable_bloom != 0u) {
        float2 uv = ((float2(px) + 0.5) / float2(float(pc.width), float(pc.height)))
                  * float2(pc.bloom_uv_scale_x, pc.bloom_uv_scale_y);
        float3 bloom = in_bloom_ap1.SampleLevel(uv, 0.0).rgb;
        if (all(isfinite(bloom))) {
            ap1 = lerp(ap1, max(bloom, float3(0.0)), clamp(pc.bloom_strength, 0.0, 1.0));
        }
    }

    bool target_rec2020 = (pc.output_encoding == 1u);
    float3 disp_lin;

    if (pc.color_mode == 1u) {
        // Mode 1: ACES 2.0 Output Transform (Hellwig 2022 JMh + 362-entry cusp LUT)
        // Mandatory rule: standalone ACES RGC is strictly DISABLED when ACES 2.0 is active!
        disp_lin = applyAces2OutputTransform(ap1, pc.peak_nits, target_rec2020, aces2_cusp_lut_362);
    } else {
        // Mode 0: ACES RGC (expanded l_cyan = 1.400) + AgX
        float3 rgc_ap1 = acesRgcExpandedCyan(ap1);
        disp_lin       = applyAgX_FromAP1(rgc_ap1, target_rec2020);
    }

    float3 encoded;
    if (pc.output_encoding == 1u) {
        encoded = linearNitsToPQ(disp_lin * pc.peak_nits);
    } else if (pc.output_encoding == 2u) {
        encoded = disp_lin * (pc.peak_nits / 80.0); // Extended linear scRGB reference white = 80 nits
    } else {
        encoded = linearToSrgb(disp_lin);
    }

    bool ok = all(isfinite(encoded));
    out_display[px] = float4(ok ? max(encoded, float3(0.0)) : float3(0.0), 1.0);
}
