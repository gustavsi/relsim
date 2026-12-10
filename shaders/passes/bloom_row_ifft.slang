import passes.bloom_common;

[[vk::binding(0, 0)]] StructuredBuffer<float2> ifft_in_buf;
[[vk::binding(1, 0)]] RWTexture2D<float4>      out_bloom_ap1;

[[vk::push_constant]] BloomFftPC pc;

groupshared float2 s_irow[2][kFftW]; // 16 KB LDS

// Wave64 Pass 3: Inverse Row Stockham FFT (N = 1024) + Exact 1/(Nx*Ny) Normalization
[shader("compute")]
[numthreads(256, 1, 1)]
void bloomRowIfftMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint y   = gid.y;
    uint tid = gtid.x;

    float ch_out[3][4];
    const float inv_norm = 1.0 / float(kFftW * kFftH);

    for (uint c = 0u; c < 3u; ++c) {
        uint plane_offset = c * (kFftH * kFftW) + y * kFftW;
        for (uint k = 0u; k < 4u; ++k) {
            uint x = tid + k * 256u;
            s_irow[0][x] = ifft_in_buf[plane_offset + x];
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

                float2 a   = s_irow[ping][i];
                float2 d   = s_irow[ping][i + half];
                float  ang = +kTwoPi * float(k) / float(m << 1u);
                float2 wd  = cmul(float2(cos(ang), sin(ang)), d);

                uint out0 = (j << 1u) + k;
                s_irow[pong][out0]     = a + wd;
                s_irow[pong][out0 + m] = a - wd;
            }
            ping = pong;
            GroupMemoryBarrierWithGroupSync();
        }

        for (uint k = 0u; k < 4u; ++k) {
            uint x = tid + k * 256u;
            float v = s_irow[ping][x].x * inv_norm;
            ch_out[c][k] = isfinite(v) ? max(v, 0.0) : 0.0;
        }
    }

    uint limit_x = (pc.mode == 2u) ? kFftW : pc.active_width;
    for (uint k = 0u; k < 4u; ++k) {
        uint x = tid + k * 256u;
        if (x < limit_x) {
            out_bloom_ap1[uint2(x, y)] = float4(ch_out[0][k], ch_out[1][k], ch_out[2][k], 1.0);
        }
    }
}
