struct SsaaClassifyPC {
    uint  width;
    uint  height;
    float doppler_threshold; // default 20.0
    uint  max_tiles;
};

[[vk::binding(0, 0)]] Texture2D<float2> in_ssaa_aux; // R16G16_SFLOAT: (D_total, edge_metric)
[[vk::binding(1, 0)]] Texture2D<float4> in_diag;     // RGBA32F: (depth, D, hit_id, ok)
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dispatch_indirect; // [0]=groupCountX, [1]=2, [2]=1
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tile_worklist;

[[vk::push_constant]] SsaaClassifyPC pc;

// Wave64 8x8 tile classifier (64x1x1 satisfies VUID-02757, zero LDS via WaveActive reductions)
[shader("compute")]
[numthreads(64, 1, 1)]
void ssaaClassifyMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 8u + (gtid.x >> 3u));
    uint2 clamped = min(px, uint2(pc.width - 1u, pc.height - 1u));

    float2 aux  = in_ssaa_aux.Load(int3(int(clamped.x), int(clamped.y), 0));
    float4 diag = in_diag.Load(int3(int(clamped.x), int(clamped.y), 0));

    float doppler = aux.x;
    float edge    = aux.y;
    float hit_id  = diag.z;

    // Exclude sub-pixel calibrated point stars (hit_id >= 2000) from silhouette trigger
    // so energy-conserving point star deposition is never smeared by 4x4 spatial filtering.
    bool  has_star   = WaveActiveAnyTrue(hit_id >= 2000.0);
    float max_d      = WaveActiveMax(doppler);
    float min_id     = WaveActiveMin(hit_id);
    float max_id     = WaveActiveMax(hit_id);
    float max_edge   = WaveActiveMax(edge);

    bool trigger = !has_star && ((max_d > pc.doppler_threshold) || (min_id != max_id) || (max_edge > 0.88));

    if (trigger && WaveIsFirstLane()) {
        uint slot;
        InterlockedAdd(dispatch_indirect[0], 1u, slot);
        if (slot < pc.max_tiles) {
            tile_worklist[slot] = (gid.x & 0xFFFFu) | ((gid.y & 0xFFFFu) << 16u);
        }
    }
}
