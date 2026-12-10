import passes.bloom_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<float2> col_fft_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> psf_otf_buf;

[[vk::push_constant]] BloomFftPC pc;

groupshared float2 s_col[2][kFftH]; // 8 KB LDS (<< 16 KB/WG budget)

// Wave64 Pass 2: Fused Forward Col FFT (N = 512) + Chromatic Airy/Aperture OTF Multiply + Inverse Col FFT
[shader("compute")]
[numthreads(256, 1, 1)]
void bloomColConvolveMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint x   = gid.x;
    uint c   = gid.z;
    uint tid = gtid.x;
    uint plane_base = c * (kFftH * kFftW);

    s_col[0][tid]        = col_fft_buf[plane_base + tid * kFftW + x];
    s_col[0][tid + 256u] = col_fft_buf[plane_base + (tid + 256u) * kFftW + x];
    GroupMemoryBarrierWithGroupSync();

    uint ping = 0u;
    for (uint s = 0u; s < kLog2H; ++s) {
        uint m    = 1u << s;
        uint pong = 1u - ping;
        uint k    = tid & (m - 1u);
        uint j    = tid - k;

        float2 a   = s_col[ping][tid];
        float2 d   = s_col[ping][tid + 256u];
        float  ang = -kTwoPi * float(k) / float(m << 1u);
        float2 wd  = cmul(float2(cos(ang), sin(ang)), d);

        uint out0 = (j << 1u) + k;
        s_col[pong][out0]     = a + wd;
        s_col[pong][out0 + m] = a - wd;
        ping = pong;
        GroupMemoryBarrierWithGroupSync();
    }

    if (pc.mode == 1u) {
        psf_otf_buf[plane_base + tid * kFftW + x]          = s_col[ping][tid];
        psf_otf_buf[plane_base + (tid + 256u) * kFftW + x] = s_col[ping][tid + 256u];
        return;
    }

    // Complex frequency-domain product with normalized chromatic diffraction OTF
    s_col[ping][tid]        = cmul(s_col[ping][tid],        psf_otf_buf[plane_base + tid * kFftW + x]);
    s_col[ping][tid + 256u] = cmul(s_col[ping][tid + 256u], psf_otf_buf[plane_base + (tid + 256u) * kFftW + x]);
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 0u; s < kLog2H; ++s) {
        uint m    = 1u << s;
        uint pong = 1u - ping;
        uint k    = tid & (m - 1u);
        uint j    = tid - k;

        float2 a   = s_col[ping][tid];
        float2 d   = s_col[ping][tid + 256u];
        float  ang = +kTwoPi * float(k) / float(m << 1u);
        float2 wd  = cmul(float2(cos(ang), sin(ang)), d);

        uint out0 = (j << 1u) + k;
        s_col[pong][out0]     = a + wd;
        s_col[pong][out0 + m] = a - wd;
        ping = pong;
        GroupMemoryBarrierWithGroupSync();
    }

    col_fft_buf[plane_base + tid * kFftW + x]          = s_col[ping][tid];
    col_fft_buf[plane_base + (tid + 256u) * kFftW + x] = s_col[ping][tid + 256u];
}
