import common.types;
import spectral.blackbody_lut;

struct BlackHolePC {
    float3 cam_forward;
    uint   width;
    float3 cam_right;
    uint   height;
    float3 cam_up;
    float  tan_half_fov_x;
    float3 v_hat;
    float  tan_half_fov_y;
    float3 bh_rel_pos;      // Supermassive black hole center relative to ship local_origin
    float  bh_rs;           // Schwarzschild radius R_s in scene units
    float3 sun0_rel_pos;    // Star 0 (Helios Prime G2V) relative to ship local_origin
    float  sun0_rad;
    float3 sun1_rel_pos;    // Star 1 (Rigel Beacon B8Ia) relative to ship local_origin
    float  sun1_rad;
    float  beta;
    float  gamma;
    float  one_minus_beta;
    float  time_s;
    float  sun0_temp;
    float  sun1_temp;
    float  mw_gain;         // Milky Way Galactic Band & Core brightness scale
    uint   rel_flags;
    float3 atmo_up;         // Local zenith normal when entering a planet's atmosphere
    float  atmo_density;    // 0 = deep space, 1 = surface sea-level atmospheric scattering
    float3 atmo_tint;       // Planet Rayleigh sky color (blue for Terra Nova, amber for Ares IV)
    float  atmo_sun_elev;   // Solar elevation at ship position (-1..+1)
};

[[vk::binding(0, 0)]] Texture2D<float4>   in_diag;        // x=t_primary, y=doppler, z=hit_id
[[vk::binding(1, 0)]] Sampler2D<float4>   blackbody_lut;
[[vk::binding(2, 0)]] RWTexture2D<float4> io_linear_xyz;

[[vk::push_constant]] BlackHolePC pc;

float3 rgbToXyzD65(float3 rgb) {
    return float3(
        0.4124564 * rgb.r + 0.3575761 * rgb.g + 0.1804375 * rgb.b,
        0.2126729 * rgb.r + 0.7151522 * rgb.g + 0.0721750 * rgb.b,
        0.0193339 * rgb.r + 0.1191920 * rgb.g + 0.9503041 * rgb.b
    );
}

float hash31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float noise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    return lerp(lerp(nx00, nx10, f.y), lerp(nx01, nx11, f.y), f.z);
}

float fbm3(float3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int k = 0; k < 3; ++k) {
        v += a * noise3D(p);
        p = p * 2.05 + float3(11.3, 5.7, 8.9);
        a *= 0.5;
    }
    return v;
}

float3 blackbodyChromXYZ(float temp_k) {
    BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, clamp(temp_k, 140.0, 9.0e6));
    if (bb.xy_cie.y > 1e-5) {
        return float3(bb.xy_cie.x / bb.xy_cie.y, 1.0, (1.0 - bb.xy_cie.x - bb.xy_cie.y) / bb.xy_cie.y);
    }
    return float3(0.95, 1.0, 1.09);
}

// Sweeping Milky Way Galactic Plane, Luminous Galactic Core Bulge & Dark Interstellar Dust Rifts
float3 evalMilkyWayCoreXYZ(float3 rd_dir, float D_obs, bool use_doppler, bool use_beaming) {
    if (pc.mw_gain <= 1e-5) {
        return float3(0.0);
    }
    // Tilted Galactic coordinate frame anchored behind Gargantua / Sgr A* (~(+0.34, +0.08, -0.94))
    float3 g_core  = normalize(float3(0.32, 0.08, -0.94));
    float3 g_north = normalize(float3(-0.34, 0.88, -0.32));
    float3 g_east  = normalize(cross(g_north, g_core));
    g_north        = normalize(cross(g_core, g_east));

    float lat  = dot(rd_dir, g_north);
    float cdot = max(dot(rd_dir, g_core), 0.0);

    // Galactic plane band + luminous central bulge
    float band  = exp(-lat * lat * 26.0);
    float bulge = pow(cdot, 14.0) * exp(-lat * lat * 12.0);

    // Multi-octave star-cloud structure & dark obscuring dust lanes
    float clouds = fbm3(rd_dir * 4.5 + float3(1.7, 3.2, -2.1));
    float fine   = fbm3(rd_dir * 13.0 + float3(-4.1, 2.3, 6.5));
    float rift   = smoothstep(0.46, 0.68, fbm3(rd_dir * 6.5 + float3(0.5, 8.1, -3.4))) * exp(-lat * lat * 140.0);

    float  dust_atten = 1.0 - 0.82 * rift;
    float3 arm_rgb    = lerp(float3(0.12, 0.22, 0.48), float3(0.72, 0.54, 0.36), clouds)
                      * (band * (0.20 + 0.95 * clouds * fine) * dust_atten);
    float3 core_rgb   = float3(0.95, 0.68, 0.42) * (bulge * (0.45 + 0.65 * clouds) * (1.0 - 0.55 * rift));
    float3 mw_rgb     = (arm_rgb * 0.48 + core_rgb * 0.72) * pc.mw_gain;

    // Relativistic Doppler color tinting & gentle beaming of the galactic background
    float3 mw_xyz = rgbToXyzD65(mw_rgb);
    if (use_doppler && abs(D_obs - 1.0) > 0.02) {
        float3 dop_chrom = blackbodyChromXYZ(5400.0 * D_obs);
        mw_xyz = dop_chrom * mw_xyz.y;
    }
    if (use_beaming) {
        float d_pow = clamp(D_obs * D_obs * D_obs * D_obs, 0.02, 250.0);
        mw_xyz *= d_pow;
    }
    return max(mw_xyz, float3(0.0));
}

// Volumetric Solar Corona & Radial Plasma Streamers around real 3D stars
float3 evalStarCoronaXYZ(float3 rd, float3 star_rel, float star_r, float star_temp,
                         float t_primary, float hit_id, float D_obs, bool use_doppler, bool use_beaming) {
    if (star_r <= 0.0) return float3(0.0);
    float t_ca = dot(star_rel, rd);
    if (t_ca <= 0.0) return float3(0.0);
    // Occluded cleanly by closer planets / jump gate / structures!
    if (hit_id != 0.0 && t_primary < t_ca - star_r * 1.1) {
        return float3(0.0);
    }

    float3 closest = rd * t_ca - star_rel;
    float  b       = length(closest);
    float  br      = b / max(star_r, 1e-4);
    if (br <= 0.98 || br > 6.5) {
        return float3(0.0);
    }

    // Radial plasma streamers rotating slowly around the star
    float3 u_ax = normalize(closest);
    float  ang_n = fbm3(u_ax * 5.2 + float3(pc.time_s * 0.06, -pc.time_s * 0.04, 1.3));
    float  streamers = 0.55 + 0.85 * ang_n;

    float  inner = pow(1.0 / max(br, 1.0), 7.5) * 2.1;
    float  outer = pow(1.0 / max(br, 1.0), 2.9) * 0.42 * streamers;
    float  fade  = smoothstep(6.5, 2.2, br);
    float  D_spec = use_doppler ? D_obs : 1.0;
    float  d4     = use_beaming ? clamp(D_obs * D_obs * D_obs * D_obs, 0.02, 250.0) : 1.0;

    // Cooler chromosphere / hot corona blackbody chromaticity
    float3 chrom = blackbodyChromXYZ(star_temp * 0.86 * D_spec);
    return max(chrom * ((inner + outer) * fade * d4), float3(0.0));
}

// Wave32 General-Relativistic Schwarzschild Black Hole + Milky Way Core + Solar Coronas Pass
[shader("compute")]
[numthreads(32, 1, 1)]
void blackholeGrMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 4u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height) {
        return;
    }

    // Reconstruct exact special-relativistic boosted ray (cancellation-free)
    float nx = ((float(px.x) + 0.5) / float(pc.width)) * 2.0 - 1.0;
    float ny = 1.0 - ((float(px.y) + 0.5) / float(pc.height)) * 2.0;
    float3 d_obs = normalize(pc.cam_forward
                           + (nx * pc.tan_half_fov_x) * pc.cam_right
                           + (ny * pc.tan_half_fov_y) * pc.cam_up);

    bool use_aber    = (pc.rel_flags & kRelFlagAberration) != 0u;
    bool use_doppler = (pc.rel_flags & kRelFlagDopplerShift) != 0u;
    bool use_beaming = (pc.rel_flags & kRelFlagBeamingD4) != 0u;

    float3 rd = d_obs;
    float  D_obs = 1.0;
    if (pc.beta > 1e-7 && use_aber) {
        float  c_para   = dot(d_obs, pc.v_hat);
        float3 d_perp   = d_obs - c_para * pc.v_hat;
        float  perp2    = dot(d_perp, d_perp);
        float  one_m_ct = (c_para >= 0.0) ? (perp2 / (1.0 + c_para)) : (1.0 - c_para);
        float  denom    = max(fma(pc.beta, one_m_ct, pc.one_minus_beta), 1e-12);
        D_obs           = 1.0 / (pc.gamma * denom);
        float rest_para = (pc.one_minus_beta - one_m_ct) / denom;
        rd              = normalize(rest_para * pc.v_hat + d_perp * D_obs);
    }

    float4 diag      = in_diag.Load(int3(int(px.x), int(px.y), 0));
    float  t_primary = diag.x;
    float  hit_id    = diag.z;
    float4 cur_lin   = io_linear_xyz[px];
    float3 out_xyz   = cur_lin.rgb;

    // 1. Add volumetric solar coronas around real 3D stars
    out_xyz += evalStarCoronaXYZ(rd, pc.sun0_rel_pos, pc.sun0_rad, pc.sun0_temp,
                                 t_primary, hit_id, D_obs, use_doppler, use_beaming);
    out_xyz += evalStarCoronaXYZ(rd, pc.sun1_rel_pos, pc.sun1_rad, pc.sun1_temp,
                                 t_primary, hit_id, D_obs, use_doppler, use_beaming);

    // 2. Supermassive Black Hole (Gargantua / Sgr A*) Scale-Invariant Schwarzschild Null-Geodesic Ray Tracer
    // All geodesic coordinates are normalized by R_s so R_s = 12,000,000 km at 4.2 AU has ZERO FP32 overflow!
    bool bh_touched = false;
    if (pc.bh_rs > 0.0) {
        float  rs        = pc.bh_rs;
        float  inv_rs    = 1.0 / rs;
        float  r_bound_n = 13.0; // Bounding radius in units of R_s
        float3 rel_n     = pc.bh_rel_pos * inv_rs; // (bh_center - cam_pos) / R_s
        float  t_ca_n    = dot(rel_n, rd);
        float3 perp_n    = rel_n - rd * t_ca_n;    // Cancellation-free impact vector in units of R_s
        float  b2_n      = dot(perp_n, perp_n);

        if (b2_n < r_bound_n * r_bound_n) {
            float half_chord_n = sqrt(max(r_bound_n * r_bound_n - b2_n, 0.0));
            float t_enter_n    = max(t_ca_n - half_chord_n, 0.0);
            float t_exit_n     = t_ca_n + half_chord_n;

            // Only trace if black hole sphere is in front of camera AND closer than solid foreground geometry
            if (t_exit_n > 0.0 && (hit_id == 0.0 || (t_enter_n * rs) < t_primary)) {
                bh_touched = true;

                // Tilted accretion disk orthonormal frame (~16 deg tilt so lensed arches frame the shadow!)
                float3 disk_n = normalize(float3(-0.14, 0.955, 0.26));
                float3 disk_u = normalize(cross(float3(0.0, 0.0, 1.0), disk_n));
                float3 disk_v = normalize(cross(disk_n, disk_u));

                // Photon position in dimensionless R_s units (always O(1..13)!)
                float3 pos    = (t_enter_n - t_ca_n) * rd - perp_n;
                float3 dir    = rd;
                float  r_isco = 2.55;
                float  r_out  = 6.20;

                float3 disk_accum = float3(0.0);
                float  trans      = 1.0;
                bool   absorbed   = false;
                float  r_min      = 1.0e9;

                for (int step = 0; step < 64; ++step) {
                    float r2 = dot(pos, pos);
                    float r  = sqrt(r2);
                    r_min    = min(r_min, r);

                    // Absorbed by Event Horizon (r <= 1.04 R_s)!
                    if (r <= 1.04) {
                        absorbed = true;
                        break;
                    }
                    // Escaped gravitational influence sphere after entry
                    if (step > 4 && r > r_bound_n * 1.04 && dot(pos, dir) > 0.0) {
                        break;
                    }

                    // Scale-invariant Schwarzschild null-geodesic bending (R_s = 1) with C1-smooth outer envelope
                    float3 c_ang  = cross(pos, dir);
                    float  h2     = dot(c_ang, c_ang);
                    float  ds     = clamp(r * 0.11, 0.045, 1.10);
                    float  inv_r5 = 1.0 / max(r2 * r2 * r, 1e-6);
                    float  env    = smoothstep(r_bound_n, r_bound_n * 0.58, r);
                    float3 acc    = (-1.5 * h2 * inv_r5 * env) * pos;

                    float3 prev_pos = pos;
                    dir = normalize(dir + acc * ds);
                    pos = prev_pos + dir * ds;

                    // Exact equatorial accretion disk plane crossing (zero step-banding!)
                    float y0 = dot(prev_pos, disk_n);
                    float y1 = dot(pos, disk_n);
                    if ((y0 > 0.0 && y1 <= 0.0) || (y0 < 0.0 && y1 >= 0.0)) {
                        float  frac_hit = abs(y0) / max(abs(y0 - y1), 1e-6);
                        float3 p_disk   = lerp(prev_pos, pos, frac_hit);
                        float  r_d      = length(p_disk);

                        if (r_d >= r_isco * 0.92 && r_d <= r_out) {
                            float px_d = dot(p_disk, disk_u);
                            float py_d = dot(p_disk, disk_v);
                            float phi  = atan2(py_d, px_d);
                            float rn   = (r_d - r_isco) / max(r_out - r_isco, 1e-4);

                            // Differential Keplerian orbital shear + turbulent plasma spiral filaments
                            float  omega = 1.35 / pow(max(r_d, 1.5), 1.5);
                            float  swirl = phi + pc.time_s * omega * 2.2 - 5.5 * log(max(r_d, 1.0));
                            float3 n_co  = float3(cos(swirl) * 2.6, sin(swirl) * 2.6, rn * 8.5);
                            float  turb  = fbm3(n_co);
                            float  rings = 0.55 + 0.45 * sin(rn * 28.0 + turb * 5.0);

                            float edge_in  = smoothstep(r_isco * 0.92, r_isco * 1.18, r_d);
                            float edge_out = pow(max(1.0 - rn, 0.0), 1.65);
                            float density  = edge_in * edge_out * (0.35 + 0.95 * turb * rings);

                            // Exact relativistic Keplerian velocity tangent vector & Doppler + gravitational redshift
                            float3 tang   = normalize(cross(disk_n, p_disk));
                            float  beta_k = clamp(sqrt(0.5 / max(r_d - 1.0, 0.35)), 0.0, 0.68);
                            float  g_k    = rsqrt(max(1.0 - beta_k * beta_k, 0.1));
                            float  grav_z = sqrt(max(1.0 - 1.0 / r_d, 0.06));
                            float  cos_a  = dot(tang, -dir);
                            float  D_disk = (1.0 / (g_k * max(1.0 - beta_k * cos_a, 0.18))) * grav_z;
                            float  D_tot  = D_disk * (use_doppler ? D_obs : 1.0);

                            float  T_disk  = lerp(9200.0, 2200.0, pow(clamp(rn, 0.0, 1.0), 0.72));
                            float3 d_chrom = blackbodyChromXYZ(T_disk * D_tot);

                            float beam  = pow(clamp(D_disk, 0.25, 2.8), 3.2) * (use_beaming ? clamp(D_obs * D_obs * D_obs * D_obs, 0.04, 100.0) : 1.0);
                            float emiss = density * (2.6 * beam) * (1.0 + 1.4 * exp(-rn * 6.0));

                            float alpha_d = clamp(density * 0.82, 0.0, 0.95);
                            disk_accum += trans * d_chrom * emiss;
                            trans      *= (1.0 - alpha_d);
                            if (trans < 0.02) {
                                break;
                            }
                        }
                    }
                }

                // Razor-sharp relativistic Photon Ring glow for rays skimming r ~ 1.5 R_s
                float  ph_dist = abs(r_min - 1.52);
                float  ph_ring = exp(-ph_dist * ph_dist * 95.0) * (absorbed ? 0.65 : 1.15);
                float3 ph_col  = blackbodyChromXYZ(7800.0 * (use_doppler ? D_obs : 1.0)) * (ph_ring * 2.2);

                if (absorbed) {
                    out_xyz = disk_accum + ph_col * trans;
                } else {
                    float3 bg_xyz = (hit_id == 0.0)
                        ? (out_xyz + evalMilkyWayCoreXYZ(dir, D_obs, use_doppler, use_beaming))
                        : out_xyz;
                    out_xyz = bg_xyz * trans + disk_accum + ph_col * trans;
                }
            }
        }
    }

    // 3. Unlensed Milky Way Galactic Plane & Bulge for open sky outside black hole sphere
    if (!bh_touched && hit_id == 0.0) {
        out_xyz += evalMilkyWayCoreXYZ(rd, D_obs, use_doppler, use_beaming);
    }

    // 4. Seamless Planetary Atmospheric Entry Sky Dome & Aerial Perspective (Terra Nova / Ares IV!)
    if (pc.atmo_density > 0.002) {
        float  dens    = clamp(pc.atmo_density, 0.0, 1.0);
        float  zenith  = dot(rd, normalize(pc.atmo_up));
        float  day_f   = smoothstep(-0.22, 0.25, pc.atmo_sun_elev);
        float  hor_f   = pow(1.0 - clamp(zenith, 0.0, 1.0), 3.2);
        float3 sky_zen = pc.atmo_tint * (0.28 + 0.72 * day_f);
        float3 sky_hor = lerp(float3(0.92, 0.52, 0.28), float3(0.72, 0.88, 1.05), day_f);
        float3 sky_rgb = lerp(sky_zen, sky_hor, hor_f) * (dens * (0.15 + 0.95 * day_f));

        // Subtle solar Mie scatter glow toward Helios Prime inside the atmosphere
        float3 to_sun = normalize(pc.sun0_rel_pos);
        float  mie    = pow(max(dot(rd, to_sun), 0.0), 12.0) * dens * day_f;
        sky_rgb      += float3(1.15, 0.92, 0.65) * (mie * 0.45);

        if (hit_id == 0.0) {
            float star_fade = 1.0 - 0.82 * dens * day_f;
            out_xyz = out_xyz * star_fade + rgbToXyzD65(sky_rgb);
        } else {
            float haze = (1.0 - exp(-t_primary * 0.00055 * dens)) * 0.65;
            out_xyz = lerp(out_xyz, rgbToXyzD65(sky_rgb * 0.85), clamp(haze, 0.0, 0.75));
        }
    }

    if (all(isfinite(out_xyz))) {
        io_linear_xyz[px] = float4(max(out_xyz, float3(0.0)), cur_lin.a);
    }
}
