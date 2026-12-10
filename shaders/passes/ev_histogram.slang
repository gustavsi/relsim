struct EvHistPC {
    uint  width;
    uint  height;
    float ev_min;   // -24.0
    float ev_range; //  64.0 (-24 .. +40)
};

[[vk::binding(0, 0)]] Texture2D<float4>        in_linear_xyz; // CIE XYZ in rgb (Y = luminance cd/m^2)
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> global_hist;   // 256 uint bins

[[vk::push_constant]] EvHistPC pc;

groupshared uint s_hist[256]; // 1 KB LDS (<< 16 KB/WG RDNA 4 budget)

// Wave64 16x16 tile histogram: 256 threads = 4 Wave64 waves, with Wave64 ballot coalescing
[shader("compute")]
[numthreads(256, 1, 1)]
void evHistogramMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    s_hist[lid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint lx = lid & 15u;
    uint ly = lid >> 4u;
    uint2 px = uint2(gid.x * 16u + lx, gid.y * 16u + ly);

    bool in_bounds = (px.x < pc.width) && (px.y < pc.height);
    uint bin = 0u;
    if (in_bounds) {
        float Y = in_linear_xyz.Load(int3(int(px.x), int(px.y), 0)).y;
        if (isfinite(Y) && Y > exp2(pc.ev_min)) {
            float ev = log2(Y);
            float norm = clamp((ev - pc.ev_min) / pc.ev_range, 0.0, 1.0);
            bin = min(uint(floor(norm * 254.0)) + 1u, 255u);
        }
    }

    // Coalesce identical bin votes inside each Wave64 before updating LDS
    if (in_bounds) {
        bool done = false;
        while (!done) {
            uint target_bin = WaveReadLaneFirst(bin);
            if (bin == target_bin) {
                uint4 mask = WaveActiveBallot(true);
                uint  cnt  = countbits(mask.x) + countbits(mask.y);
                if (WaveIsFirstLane()) {
                    InterlockedAdd(s_hist[target_bin], cnt);
                }
                done = true;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint local_cnt = s_hist[lid];
    if (local_cnt > 0u) {
        InterlockedAdd(global_hist[lid], local_cnt);
    }
}
