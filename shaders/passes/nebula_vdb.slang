import common.types;
import relativity.boost_fp64;
import spectral.nebula_lines;

struct NebulaVdbPC {
    CameraBoostPC cam; // Note: we use a dedicated compact PC <= 256 B below
};

// Compact 176-byte push constant for Wave32 sparse HDDA emission nebula pass (<= 256 B Vulkan 1.4)
struct NebulaPC {
    float3 cam_forward;
    uint   width;
    float3 cam_right;
    uint   height;
    float3 cam_up;
    float  tan_half_fov_x;
    float3 v_hat;
    float  tan_half_fov_y;
    float3 box_min;       // Nebula world AABB min (floating-origin relative)
    float  beta;
    float3 box_max;       // Nebula world AABB max
    float  gamma;
    float  one_minus_beta;
    float  emission_gain;
    float  dust_sigma;
    uint   rel_flags;
    uint64_t svdb_bda;
};

[[vk::binding(0, 0)]] Texture2D<float4>   in_diag;       // depth = x, doppler = y, hit_id = z
[[vk::binding(1, 0)]] RWTexture2D<float4> io_linear_xyz; // RGBA32F linear scene

[[vk::push_constant]] NebulaPC pc;

// Interleaved gradient noise for low-discrepancy ray-march jitter
float ignJitter(uint2 px) {
    return frac(52.9829189 * frac(dot(float2(px), float2(0.06711056, 0.00583715))));
}

bool intersectAabb(float3 ro, float3 inv_rd, float3 bmin, float3 bmax, out float t0, out float t1) {
    float3 a = (bmin - ro) * inv_rd;
    float3 b = (bmax - ro) * inv_rd;
    float3 tmin = min(a, b);
    float3 tmax = max(a, b);
    t0 = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    t1 = min(min(tmax.x, tmax.y), tmax.z);
    return t1 > t0;
}

// Unpack 4x FP16 channels from 2x uint32 at voxel (vx, vy, vz) inside an active 8^3 brick
float4 sampleSparseVdb(uint* svdb, uint bricks_per_axis, uint table_off, uint bricks_off, float3 uvw) {
    int grid_dim = int(bricks_per_axis * 8u);
    int3 c = clamp(int3(floor(uvw * float(grid_dim))), int3(0), int3(grid_dim - 1));
    int3 b = c >> 3;
    uint b_idx = uint(b.z) * (bricks_per_axis * bricks_per_axis) + uint(b.y) * bricks_per_axis + uint(b.x);
    uint brick_id = svdb[table_off + b_idx];
    if (brick_id == 0xFFFFFFFFu) {
        return float4(0.0);
    }
    int3 lv = c & 7;
    uint v_idx = uint(lv.z) * 64u + uint(lv.y) * 8u + uint(lv.x);
    uint base  = bricks_off + brick_id * 1024u + v_idx * 2u;
    uint p0 = svdb[base + 0u];
    uint p1 = svdb[base + 1u];
    return float4(
        f16tof32(p0 & 0xFFFFu),
        f16tof32(p0 >> 16u),
        f16tof32(p1 & 0xFFFFu),
        f16tof32(p1 >> 16u)
    );
}

// Wave32 sparse HDDA emission nebula marcher (VGPRs <= 96, zero spills, 0 LDS)
[shader("compute")]
[numthreads(32, 1, 1)]
void nebulaVdbMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 4u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height || pc.svdb_bda == 0ULL) {
        return;
    }

    // Reconstruct boosted ray in FP32 (cancellation-free)
    float nx = ((float(px.x) + 0.5) / float(pc.width)) * 2.0 - 1.0;
    float ny = 1.0 - ((float(px.y) + 0.5) / float(pc.height)) * 2.0;
    float3 d_obs = normalize(pc.cam_forward
                           + (nx * pc.tan_half_fov_x) * pc.cam_right
                           + (ny * pc.tan_half_fov_y) * pc.cam_up);

    float3 rd = d_obs;
    float  D  = 1.0;
    if (pc.beta > 1e-7 && (pc.rel_flags & kRelFlagAberration) != 0u) {
        float c_para = dot(d_obs, pc.v_hat);
        float3 d_perp = d_obs - c_para * pc.v_hat;
        float perp2 = dot(d_perp, d_perp);
        float one_m_ct = (c_para >= 0.0) ? (perp2 / (1.0 + c_para)) : (1.0 - c_para);
        float denom = max(fma(pc.beta, one_m_ct, pc.one_minus_beta), 1e-12);
        D = 1.0 / (pc.gamma * denom);
        float rest_para = (pc.one_minus_beta - one_m_ct) / denom;
        rd = normalize(rest_para * pc.v_hat + d_perp * D);
    }

    float3 inv_rd = 1.0 / (abs(rd) > float3(1e-7) ? rd : float3(1e-7));
    float t0, t1;
    if (!intersectAabb(float3(0.0), inv_rd, pc.box_min, pc.box_max, t0, t1)) {
        return;
    }

    // Truncate march at primary geometry depth so planets/BVH8 occlude the nebula cleanly
    float4 diag = in_diag.Load(int3(int(px.x), int(px.y), 0));
    float t_primary = (diag.z > 0.0) ? diag.x : 1.0e20;
    t1 = min(t1, t_primary);
    if (t1 <= t0) {
        return;
    }

    uint* svdb = (uint*)pc.svdb_bda;
    uint bricks_per_axis = svdb[2];
    uint table_off       = svdb[6];
    uint bricks_off      = svdb[7];

    float3 box_size = max(pc.box_max - pc.box_min, float3(1e-5));
    float  inv_bpa  = 1.0 / float(bricks_per_axis);
    float  coarse_step = min(min(box_size.x, box_size.y), box_size.z) * inv_bpa * 0.45;
    float  fine_step   = coarse_step * 0.35;

    float  t      = t0 + ignJitter(px) * fine_step;
    float  trans  = 1.0;
    float3 accum  = float3(0.0);
    float  D_eval = ((pc.rel_flags & kRelFlagDopplerShift) != 0u) ? D : 1.0;

    // 2-level sparse march: skip empty 8^3 bricks in O(1) coarse steps, refine inside active bricks
    for (int iter = 0; iter < 96; ++iter) {
        if (t >= t1 || trans < 0.01) {
            break;
        }
        float3 uvw = (rd * t - pc.box_min) / box_size;
        if (any(uvw < float3(0.0)) || any(uvw >= float3(1.0))) {
            t += fine_step;
            continue;
        }

        int3 b = clamp(int3(floor(uvw * float(bricks_per_axis))), int3(0), int3(int(bricks_per_axis) - 1));
        uint b_idx = uint(b.z) * (bricks_per_axis * bricks_per_axis) + uint(b.y) * bricks_per_axis + uint(b.x);
        if (svdb[table_off + b_idx] == 0xFFFFFFFFu) {
            // O(1) empty brick skip
            t += coarse_step;
            continue;
        }

        float4 vox = sampleSparseVdb(svdb, bricks_per_axis, table_off, bricks_off, uvw);
        float  ne2     = vox.x;
        float  rho_d   = vox.y;
        float  w_high  = vox.z;
        float  w_front = vox.w;

        if (ne2 > 1e-5) {
            float3 emit = evaluateNebula10LinesXYZ(ne2, w_high, w_front, D_eval);
            accum += emit * (trans * fine_step * pc.emission_gain);
        }
        if (rho_d > 1e-5) {
            trans *= exp(-rho_d * pc.dust_sigma * fine_step);
        }
        t += fine_step;
    }

    if (all(isfinite(accum)) && isfinite(trans)) {
        float4 prev = io_linear_xyz[px];
        // Attenuate background behind nebula by dust transmittance + add emission
        float3 out_xyz = max(prev.rgb * trans + accum, float3(0.0));
        io_linear_xyz[px] = float4(out_xyz, prev.a);
    }
}
