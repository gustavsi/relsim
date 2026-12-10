struct VisibleStar {
    float sx;
    float sy;
    float dist_m;
    float flux_x;
    float flux_y;
    float flux_z;
    uint  flags;
    uint  pad0;
};

struct StarSplatPC {
    uint  width;
    uint  height;
    uint  tiles_x;
    uint  tiles_y;
    uint  max_stars_per_tile;
    float tan_half_fov_x;
    float tan_half_fov_y;
    float gain_scale;
};

[[vk::binding(0, 0)]] StructuredBuffer<VisibleStar> visible_stars;
[[vk::binding(1, 0)]] StructuredBuffer<uint>        tile_counts;
[[vk::binding(2, 0)]] StructuredBuffer<uint>        tile_indices;
[[vk::binding(3, 0)]] Texture2D<float4>             in_diag;        // depth = x, hit_id = z
[[vk::binding(4, 0)]] RWTexture2D<float4>           io_linear_xyz;  // RGBA32F linear scene

[[vk::push_constant]] StarSplatPC pc;

static const uint kLdsMaxStars = 128u;
groupshared VisibleStar s_stars[kLdsMaxStars]; // 128 * 32 B = 4 KB LDS (<< 16 KB/WG budget)

float pixelSolidAngle(uint2 px, in StarSplatPC p) {
    float nx = ((float(px.x) + 0.5) / float(p.width))  * 2.0 - 1.0;
    float ny = 1.0 - ((float(px.y) + 0.5) / float(p.height)) * 2.0;
    float tx = nx * p.tan_half_fov_x;
    float ty = ny * p.tan_half_fov_y;
    float dA = (2.0 * p.tan_half_fov_x / float(p.width))
             * (2.0 * p.tan_half_fov_y / float(p.height));
    float r2 = 1.0 + tx * tx + ty * ty;
    return dA / (r2 * sqrt(r2));
}

// Wave64 tiled 16x16 star splatter: 64 threads per tile, each lane processes a 2x2 pixel block
[shader("compute")]
[numthreads(64, 1, 1)]
void starSplatMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tidx  = gid.y * pc.tiles_x + gid.x;
    uint count = min(tile_counts[tidx], min(pc.max_stars_per_tile, kLdsMaxStars));
    if (count == 0u) {
        return;
    }

    // Cooperative load into 4 KB LDS
    for (uint i = gtid.x; i < count; i += 64u) {
        uint vidx = tile_indices[tidx * pc.max_stars_per_tile + i];
        s_stars[i] = visible_stars[vidx];
    }
    GroupMemoryBarrierWithGroupSync();

    // Map 64 lanes -> 8x8 blocks of 2x2 pixels covering the 16x16 tile
    uint lx = (gtid.x & 7u) * 2u;
    uint ly = (gtid.x >> 3u) * 2u;

    for (uint dy = 0u; dy < 2u; ++dy) {
        for (uint dx = 0u; dx < 2u; ++dx) {
            uint2 px = uint2(gid.x * 16u + lx + dx, gid.y * 16u + ly + dy);
            if (px.x >= pc.width || px.y >= pc.height) {
                continue;
            }

            float4 diag = in_diag.Load(int3(int(px.x), int(px.y), 0));
            float  t_primary = diag.x;
            float  hit_id    = diag.z;

            float  inv_omega_px = 1.0 / max(pixelSolidAngle(px, pc), 1e-20);
            float3 accum = float3(0.0);

            for (uint s = 0u; s < count; ++s) {
                VisibleStar st = s_stars[s];
                // Depth occlusion test against planets / BVH8 mega-structures
                if (hit_id != 0.0 && st.dist_m >= t_primary) {
                    continue;
                }
                float rx = float(px.x) - st.sx;
                float ry = float(px.y) - st.sy;
                if (abs(rx) > 1.5 || abs(ry) > 1.5) {
                    continue;
                }
                float r2 = rx * rx + ry * ry;
                // Energy-conserving dual-lobe optical PSF: crisp pinpoint core + delicate Airy wing halo
                float w = exp(-0.5 * r2 / (0.50 * 0.50)) * 0.48
                        + exp(-0.5 * r2 / (1.05 * 1.05)) * 0.065;
                accum += float3(st.flux_x, st.flux_y, st.flux_z) * (w * inv_omega_px * pc.gain_scale);
            }

            if (any(accum > float3(0.0)) && all(isfinite(accum))) {
                float4 prev = io_linear_xyz[px];
                io_linear_xyz[px] = float4(prev.rgb + accum, prev.a);
            }
        }
    }
}
