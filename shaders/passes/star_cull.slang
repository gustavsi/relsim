import common.types;
import spectral.blackbody_lut;

// Exact 32-byte StarGPU matching tools/assets/build_stars_gaia_athyg.py & C++ StarGPU
struct StarGPU {
    float pos_x;
    float pos_y;
    float pos_z;
    float lum_solar;
    float teff_k;
    float radius_rsun;
    uint  vel_xy_i16;
    uint  vel_z_flags_u16;
};

// Compact 32-byte culled visible star binned into 16x16 tiles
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

struct StarCullPC {
    float3 cam_forward;
    uint   star_count;
    float3 cam_right;
    uint   width;
    float3 cam_up;
    uint   height;
    float3 v_hat;
    float  beta;
    float3 cam_pos_pc;
    float  gamma;
    float  one_minus_beta;
    float  tan_half_fov_x;
    float  tan_half_fov_y;
    float  ev_cull_floor;
    uint   tiles_x;
    uint   tiles_y;
    uint   max_stars_per_tile;
    uint   max_visible_stars;
    uint   max_promoted;
    uint   rel_flags;
    uint64_t catalog_bda;
};

[[vk::binding(0, 0)]] Sampler2D<float4> blackbody_lut;
[[vk::binding(1, 0)]] RWStructuredBuffer<VisibleStar> visible_stars;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>        counters;      // [0]=visible_count, [1]=promoted_count
[[vk::binding(3, 0)]] RWStructuredBuffer<uint>        tile_counts;   // tiles_x * tiles_y
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>        tile_indices;  // (tiles_x * tiles_y) * max_stars_per_tile
[[vk::binding(5, 0)]] RWStructuredBuffer<AnalyticSphere> promoted_spheres;

[[vk::push_constant]] StarCullPC pc;

static const float kParsecM     = 3.0856775814913673e16;
static const float kSolarRadM   = 6.957e8;
static const float kPi          = 3.14159265358979323846;

// Wave64 star catalog culler, aberrator, analytic promoter, and 16x16 tile binner
[shader("compute")]
[numthreads(64, 1, 1)]
void starCullMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.star_count) {
        return;
    }

    StarGPU* cat = (StarGPU*)pc.catalog_bda;
    StarGPU st = cat[idx];

    float3 rel_pc = float3(st.pos_x, st.pos_y, st.pos_z) - pc.cam_pos_pc;
    float  dist_pc = length(rel_pc);
    bool resolved = (st.vel_z_flags_u16 & (1u << 27u)) != 0u;
    if (dist_pc < (resolved ? 0.002 : 1e-6)) {
        return;
    }
    float3 d_rest = rel_pc / dist_pc;
    float  dist_m = dist_pc * kParsecM;

    // Exact cancellation-free forward aberration (rest direction -> observer direction)
    float3 d_obs = d_rest;
    float  D     = 1.0;

    if (pc.beta > 1e-7 && (pc.rel_flags & kRelFlagAberration) != 0u) {
        float cw = dot(d_rest, pc.v_hat);
        float3 d_perp = d_rest - cw * pc.v_hat;
        // Cancellation-free 1 + beta * cw: when cw < 0 use (1 - beta) + beta * (1 + cw)
        float one_p_bcw = (cw >= 0.0)
            ? (1.0 + pc.beta * cw)
            : fma(pc.beta, 1.0 + cw, pc.one_minus_beta);
        one_p_bcw = max(one_p_bcw, 1e-12);

        D = pc.gamma * one_p_bcw;
        float cos_obs = (cw + pc.beta) / one_p_bcw;
        float inv_g_den = 1.0 / (pc.gamma * one_p_bcw);
        d_obs = normalize(cos_obs * pc.v_hat + d_perp * inv_g_den);
    }

    // Frustum projection onto observer pinhole camera
    float z_proj = dot(d_obs, pc.cam_forward);
    if (z_proj <= 1e-5) {
        return;
    }
    float nx = dot(d_obs, pc.cam_right) / (z_proj * pc.tan_half_fov_x);
    float ny = dot(d_obs, pc.cam_up)    / (z_proj * pc.tan_half_fov_y);
    if (abs(nx) > 1.05 || abs(ny) > 1.05) {
        return;
    }

    float sx = (nx * 0.5 + 0.5) * float(pc.width)  - 0.5;
    float sy = (0.5 - ny * 0.5) * float(pc.height) - 0.5;

    float pixel_angle = (2.0 * pc.tan_half_fov_y) / max(float(pc.height), 1.0);
    float radius_m    = max(st.radius_rsun, 0.01) * kSolarRadM;
    float theta_app   = (2.0 * radius_m) / max(dist_m * max(D, 1e-6), 1.0);
    float theta_px    = theta_app / pixel_angle;

    // Analytic promotion when star disk exceeds 0.25 px (close approach or 0.001 deg telephoto)
    if (theta_px > 0.25) {
        uint pslot;
        InterlockedAdd(counters[1], 1u, pslot);
        if (pslot < pc.max_promoted) {
            AnalyticSphere sph;
            sph.center        = rel_pc * kParsecM;
            sph.radius        = radius_m;
            sph.albedo_xyz    = float3(1.0);
            sph.emissive_scale = 1.0;
            sph.vel_beta      = float3(0.0);
            sph.gamma         = 1.0;
            sph.temp_k        = st.teff_k;
            sph.material_id   = 2u;
            sph.rest_bol_flux = 1.0;
            sph.atmosphere_km = 0.0;
            sph.center_d_x    = double(rel_pc.x) * double(kParsecM);
            sph.center_d_y    = double(rel_pc.y) * double(kParsecM);
            sph.center_d_z    = double(rel_pc.z) * double(kParsecM);
            sph.radius_d      = double(radius_m);
            sph.light_dir = float3(0);
            sph.surface_seed = 0;
            promoted_spheres[pslot] = sph;
        }
        // Keep splatting close-approach stars so stars passing close by during 3D interstellar flight never vanish!
    }

    // Sub-pixel blackbody CIE XYZ flux with interstellar extinction A_V (bits 0..9 -> 0..10 mag)
    float D_spec = ((pc.rel_flags & kRelFlagDopplerShift) != 0u) ? D : 1.0;
    BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, st.teff_k * D_spec);
    if (bb.L_vis <= 0.0) {
        return;
    }

    uint  av_q   = (st.vel_z_flags_u16 >> 16u) & 0x3FFu;
    float av_mag = float(av_q) * (10.0 / 1023.0);
    float ext    = exp2(-1.3287712 * av_mag); // 10^(-0.4 * A_V)

    // Apparent solid angle Omega_app = pi * (theta_app / 2)^2; surface radiance = bb.xyz (already T_app = D * T)
    float r_ang      = 0.5 * theta_app;
    float omega_app  = kPi * r_ang * r_ang;
    float3 flux_xyz  = bb.xyz * (omega_app * ext);

    if (!all(isfinite(flux_xyz)) || flux_xyz.y < pc.ev_cull_floor) {
        return;
    }

    uint vslot;
    InterlockedAdd(counters[0], 1u, vslot);
    if (vslot >= pc.max_visible_stars) {
        return;
    }

    VisibleStar vs;
    vs.sx     = sx;
    vs.sy     = sy;
    vs.dist_m = dist_m;
    vs.flux_x = flux_xyz.x;
    vs.flux_y = flux_xyz.y;
    vs.flux_z = flux_xyz.z;
    vs.flags  = 0u;
    vs.pad0   = 0u;
    visible_stars[vslot] = vs;

    // Bin into all touched 16x16 screen tiles (including 3x3 PSF footprint radius = 1.5 px)
    int tx0 = max(0, int(floor((sx - 1.5) / 16.0)));
    int tx1 = min(int(pc.tiles_x) - 1, int(floor((sx + 1.5) / 16.0)));
    int ty0 = max(0, int(floor((sy - 1.5) / 16.0)));
    int ty1 = min(int(pc.tiles_y) - 1, int(floor((sy + 1.5) / 16.0)));

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            uint tidx = uint(ty) * pc.tiles_x + uint(tx);
            uint local_slot;
            InterlockedAdd(tile_counts[tidx], 1u, local_slot);
            if (local_slot < pc.max_stars_per_tile) {
                tile_indices[tidx * pc.max_stars_per_tile + local_slot] = vslot;
            }
        }
    }
}
