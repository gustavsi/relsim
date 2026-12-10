import passes.bloom_common;
import color.color_management;

[[vk::binding(0, 0)]] Texture2D<float4>               in_linear_xyz;
[[vk::binding(1, 0)]] StructuredBuffer<ExposureState> exposure_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float>         in_psf_spatial;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2>      fft_buf;

[[vk::push_constant]] BloomFftPC pc;

groupshared float2 s_row[2][kFftW]; // 16 KB LDS (exact RDNA 4 <= 16 KB/WG budget)

// Wave64 Pass 1: NaN/Inf Sanitize + Pre-Expose + >=12.5% Zero-Pad + Forward Row FFT (N = 1024)
[shader("compute")]
[numthreads(256, 1, 1)]
void bloomRowFftMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint y   = gid.y;
    uint c   = gid.z;
    uint tid = gtid.x;

    float pre_exp = (pc.override_exposure > 0.0) ? pc.override_exposure : exposure_buf[0].exposure_scale;
    if (!isfinite(pre_exp) || pre_exp <= 0.0) {
        pre_exp = 1.0;
    }

    uint plane_offset = c * (kFftH * kFftW) + y * kFftW;

    for (uint k = 0u; k < 4u; ++k) {
        uint x = tid + k * 256u;
        float val = 0.0;

        if (pc.mode == 1u) {
            val = in_psf_spatial[plane_offset + x];
        } else if (pc.mode == 2u) {
            if (x == (pc.active_width >> 1u) && y == (pc.active_height >> 1u)) {
                val = 1.0;
            }
        } else if (x < pc.active_width && y < pc.active_height) {
            float sx0 = (float(x) + 0.25) * (float(pc.src_width)  / float(pc.active_width));
            float sy0 = (float(y) + 0.25) * (float(pc.src_height) / float(pc.active_height));
            float sx1 = (float(x) + 0.75) * (float(pc.src_width)  / float(pc.active_width));
            float sy1 = (float(y) + 0.75) * (float(pc.src_height) / float(pc.active_height));

            int2 maxc = int2(int(pc.src_width) - 1, int(pc.src_height) - 1);
            int2 p00 = clamp(int2(int(sx0), int(sy0)), int2(0), maxc);
            int2 p10 = clamp(int2(int(sx1), int(sy0)), int2(0), maxc);
            int2 p01 = clamp(int2(int(sx0), int(sy1)), int2(0), maxc);
            int2 p11 = clamp(int2(int(sx1), int(sy1)), int2(0), maxc);

            float3 s00 = in_linear_xyz.Load(int3(p00, 0)).rgb;
            float3 s10 = in_linear_xyz.Load(int3(p10, 0)).rgb;
            float3 s01 = in_linear_xyz.Load(int3(p01, 0)).rgb;
            float3 s11 = in_linear_xyz.Load(int3(p11, 0)).rgb;

            // Strict pre-FFT NaN/Inf sanitization + pre-exposure clamp
            s00 = all(isfinite(s00)) ? clamp(xyzToAcesAp1(s00) * pre_exp, float3(0.0), float3(65000.0)) : float3(0.0);
            s10 = all(isfinite(s10)) ? clamp(xyzToAcesAp1(s10) * pre_exp, float3(0.0), float3(65000.0)) : float3(0.0);
            s01 = all(isfinite(s01)) ? clamp(xyzToAcesAp1(s01) * pre_exp, float3(0.0), float3(65000.0)) : float3(0.0);
            s11 = all(isfinite(s11)) ? clamp(xyzToAcesAp1(s11) * pre_exp, float3(0.0), float3(65000.0)) : float3(0.0);

            float3 avg = 0.25 * (s00 + s10 + s01 + s11);
            val = (c == 0u) ? avg.r : ((c == 1u) ? avg.g : avg.b);
        }
        s_row[0][x] = float2(val, 0.0);
    }
    GroupMemoryBarrierWithGroupSync();

    uint ping = 0u;
    for (uint s = 0u; s < kLog2W; ++s) {
        uint m    = 1u << s;
        uint half = kFftW >> 1u;
        uint pong = 1u - ping;

        for (uint b = 0u; b < 2u; ++b) {
            uint i = tid + b * 256u;
            uint k = i & (m - 1u);
            uint j = i - k;

            float2 a   = s_row[ping][i];
            float2 d   = s_row[ping][i + half];
            float  ang = -kTwoPi * float(k) / float(m << 1u);
            float2 wd  = cmul(float2(cos(ang), sin(ang)), d);

            uint out0 = (j << 1u) + k;
            s_row[pong][out0]     = a + wd;
            s_row[pong][out0 + m] = a - wd;
        }
        ping = pong;
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint k = 0u; k < 4u; ++k) {
        uint x = tid + k * 256u;
        fft_buf[plane_offset + x] = s_row[ping][x];
    }
}
