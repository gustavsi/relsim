module scene_trace;

import common.types;
import relativity.boost_fp64;
import relativity.ray_cones;
import spectral.blackbody_lut;
import spectral.bands16;

public struct TraceSampleResult {
    public float3 rad_xyz;
    public float  t_best;
    public float  doppler_total;
    public float  hit_id;
    public float  edge_metric;
    public bool   finite_ok;
};

bool intersectSphereStable(float3 ro, float3 rd, float3 center, float radius, out float t_hit, out float3 n_hit) {
    float3 oc = center - ro;
    float  b  = dot(oc, rd);
    if (b < 0.0) {
        t_hit = 0.0;
        n_hit = float3(0.0);
        return false;
    }
    float3 perp = oc - b * rd;
    float  d2   = dot(perp, perp);
    float  r2   = radius * radius;
    if (d2 > r2) {
        t_hit = 0.0;
        n_hit = float3(0.0);
        return false;
    }
    float thc = sqrt(max(r2 - d2, 0.0));
    float t0  = b - thc;
    float t1  = b + thc;
    bool  use_t0 = (t0 > 1e-6);
    t_hit = use_t0 ? t0 : t1;
    if (t_hit <= 1e-6) {
        n_hit = float3(0.0);
        return false;
    }
    // Cancellation-free normal even at 1 AU .. 100 AU floating-origin distances!
    n_hit = normalize((use_t0 ? -thc : thc) * rd - perp);
    return true;
}

bool hitBoundingSphere(float3 ro, float3 rd, float3 center, float radius) {
    float3 oc   = center - ro;
    float  b    = dot(oc, rd);
    float3 perp = oc - max(b, 0.0) * rd;
    return dot(perp, perp) <= radius * radius;
}

bool intersectSphereFP64(double3 ro, double3 rd, double3 center, double radius, out double t_hit) {
    double3 oc = center - ro;
    double  b  = dot(oc, rd);
    if (b < 0.0) {
        t_hit = 0.0;
        return false;
    }
    double3 perp = oc - b * rd;
    double  d2   = dot(perp, perp);
    double  r2   = radius * radius;
    if (d2 > r2) {
        t_hit = 0.0;
        return false;
    }
    double thc = sqrt(max(r2 - d2, 0.0));
    double t0  = b - thc;
    double t1  = b + thc;
    t_hit = (t0 > 1e-12) ? t0 : t1;
    return t_hit > 1e-12;
}

float pixelSolidAngle(double2 pixel_pos, in CameraBoostPC p) {
    float nx = float((pixel_pos.x / double(p.width)) * 2.0 - 1.0);
    float ny = float(1.0 - (pixel_pos.y / double(p.height)) * 2.0);
    float tx = nx * p.tan_half_fov_x;
    float ty = ny * p.tan_half_fov_y;
    float dA = (2.0 * p.tan_half_fov_x / float(p.width))
             * (2.0 * p.tan_half_fov_y / float(p.height));
    float r2 = 1.0 + tx * tx + ty * ty;
    return dA / (r2 * sqrt(r2));
}

// Shared unified ray-tracing + 16-band spectral shading kernel for primary_ray & ssaa_resolve
// Exact Rec.709 / sRGB linear -> CIE 1931 XYZ (D65) for physically consistent rich interactive shading
float3 rgbToXyzD65(float3 rgb) {
    return float3(
        0.4124564 * rgb.r + 0.3575761 * rgb.g + 0.1804375 * rgb.b,
        0.2126729 * rgb.r + 0.7151522 * rgb.g + 0.0721750 * rgb.b,
        0.0193339 * rgb.r + 0.1191920 * rgb.g + 0.9503041 * rgb.b
    );
}

// Compact register-frugal 3D value noise & 3-octave fBM for next-gen interactive planets & hulls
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
        p = p * 2.07 + float3(13.1, 7.7, 5.3);
        a *= 0.5;
    }
    return v;
}

float3 shadeSciFiHullXYZ(float3 p_hit, float3 n_face, float3 rd, float3 light_dir,
                         float3 base_tint, float d4, uint inst_id) {
    float3 v_dir = -rd;
    float3 h_dir = normalize(light_dir + v_dir);
    float  ndotl = max(dot(n_face, light_dir), 0.03);
    float  ndoth = max(dot(n_face, h_dir), 0.0);
    float  ndotv = max(dot(n_face, v_dir), 0.001);

    // Triplanar hull armor plate seams & recessed tech panels
    float2 uv = (abs(n_face.z) > 0.5) ? p_hit.xy
              : (abs(n_face.x) > 0.5) ? p_hit.zy : p_hit.xz;
    float2 g1 = abs(frac(uv * 1.15) - 0.5);
    float2 g2 = abs(frac(uv * 3.45) - 0.5);
    float  seam  = smoothstep(0.46, 0.495, max(g1.x, g1.y));
    float  micro = smoothstep(0.47, 0.495, max(g2.x, g2.y));
    float  tile_h = hash31(float3(floor(uv * 1.15), float(inst_id & 31u)));

    // Metallic gunmetal titanium armor albedo + specular GGX sheen (in linear Rec.709 -> CIE XYZ)
    float3 metal_rgb = base_tint * (0.09 + 0.09 * tile_h) * (1.0 - 0.58 * seam - 0.22 * micro);
    float  rough = lerp(0.24, 0.48, tile_h);
    float  a2    = rough * rough;
    float  denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float  spec  = (a2 / max(3.14159 * denom * denom, 1e-4)) * 0.22;
    float  fres  = pow(1.0 - ndotv, 5.0);

    // Crisp recessed cyan/amber station windows & navigation strips
    float win_cell = hash31(float3(floor(uv * 5.0), float(inst_id & 15u) + 3.1));
    float win_mask = step(0.89, win_cell) * step(max(g2.x, g2.y), 0.22) * (1.0 - seam);
    float3 win_col = ((inst_id & 1u) == 0u) ? float3(0.25, 0.85, 1.35) : float3(1.35, 0.72, 0.20);

    float3 col_rgb = metal_rgb * (ndotl * 1.25 + 0.06) + float3(0.75, 0.85, 1.0) * (spec * ndotl + fres * 0.12);
    col_rgb += win_col * win_mask * 1.15;
    return rgbToXyzD65(col_rgb) * d4;
}

public TraceSampleResult traceRelativisticSample(double2 pixel_pos,
                                                 bool is_center_probe,
                                                 bool enable_point_stars,
                                                 in CameraBoostPC pc,
                                                 RaytracingAccelerationStructure tlas_array[9],
                                                 Sampler2D<float4> blackbody_lut,
                                                 Sampler2D<float4> surface_tex,
                                                 Texture2D<float4> materials_16band,
                                                 Sampler2D<float4> atmo_lut[4],
                                                 Sampler2D<float>  cmb_oct_map,
                                                 Sampler2D<float4> dust_oct_map) {
    BoostResult br = boostCameraRaySubpixel(pixel_pos, pc);
    float3 ro    = pc.cam_origin;
    float3 rd    = br.d_rest;
    float  D_obs = br.doppler;
    float  pixel_angle = (2.0 * pc.tan_half_fov_y) / max(float(pc.height), 1.0);

    float  t_best        = 1.0e20;
    float  D_best        = D_obs;
    float3 rad_xyz       = float3(0.0);
    float  hit_id        = 0.0;
    float  edge_metric   = 0.0;
    int    best_sph_idx  = -1;
    float  best_tau_emit = float(pc.t_obs_scene);

    bool use_beaming = (pc.flags & kRelFlagBeamingD4) != 0u;
    bool use_doppler = (pc.flags & kRelFlagDopplerShift) != 0u;

    // 1. Analytic spheres (evaluated in S_obj; supports 16-band reflectance + 16-band atmosphere)
    if (pc.scene_mode == 0u && pc.sphere_count > 0u) {
        for (uint i = 0u; i < pc.sphere_count; ++i) {
            AnalyticSphere s = pc.spheres[i];
            float  beta_s  = length(s.vel_beta);
            float  t_world = 0.0;
            float3 n_hit   = float3(0.0);
            float  D_tot   = D_obs;
            float  tau_em  = float(pc.t_obs_scene);
            bool   hit     = false;
            float3 rd_eval = rd;

            if (beta_s > 1e-6 && (pc.flags & kRelFlagFiniteLightTime) != 0u) {
                float3 v_hat_s = s.vel_beta / beta_s;
                ObjectFrameRay oray = transformRayToObjectFrame(
                    ro, float(pc.t_obs_scene), rd, s.center, v_hat_s, beta_s, s.gamma);
                float t_obj;
                if (intersectSphereStable(oray.o_obj, oray.d_obj, float3(0.0), s.radius, t_obj, n_hit)) {
                    t_world = t_obj / oray.kappa_obj;
                    D_tot   = D_obs / oray.kappa_obj;
                    tau_em  = oray.t_obs_obj - t_obj;
                    rd_eval = oray.d_obj;
                    hit     = true;
                }
            } else {
                if (intersectSphereStable(ro, rd, s.center, s.radius, t_world, n_hit)) {
                    tau_em = float(pc.t_obs_scene) - t_world;
                    hit    = true;
                }
            }

            if (hit && t_world < t_best) {
                t_best        = t_world;
                D_best        = D_tot;
                hit_id        = float(1u + i);
                best_sph_idx  = int(i);
                best_tau_emit = tau_em;
                edge_metric   = 1.0 - abs(dot(n_hit, rd_eval));

                float D_spec = use_doppler ? D_tot : 1.0;
                float d4     = use_beaming ? (D_tot * D_tot * D_tot * D_tot) : 1.0;

                if (s.material_id == 300u && (pc.flags & kRelFlagRichVisuals) != 0u) {
                    // Real 3D Blazing Star Photosphere: boiling convection granulation, sunspots & Eddington limb darkening
                    float  mu_view = max(-dot(n_hit, rd_eval), 0.001);
                    float  limb    = 0.30 + 0.70 * pow(mu_view, 0.55);
                    float  t_anim  = float(pc.t_obs_scene) * 0.08;
                    float  gran    = fbm3(n_hit * 9.5 + float3(t_anim, -t_anim * 0.7, t_anim * 0.5));
                    float  spot    = smoothstep(0.76, 0.90, fbm3(n_hit * 3.4 - float3(t_anim * 0.3, 1.2, 2.7)));
                    float  t_local = s.temp_k * (0.74 + 0.38 * gran) * (0.76 + 0.24 * limb) * (1.0 - 0.36 * spot);
                    BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, max(t_local * D_spec, 120.0));
                    float3 chrom = (bb.xy_cie.y > 1e-5)
                        ? float3(bb.xy_cie.x / bb.xy_cie.y, 1.0, (1.0 - bb.xy_cie.x - bb.xy_cie.y) / bb.xy_cie.y)
                        : float3(1.0);
                    float  lum = s.emissive_scale * (0.75 + 2.65 * pow(limb, 1.35)) * (0.70 + 0.55 * gran) * (1.0 - 0.65 * spot);
                    rad_xyz = max(chrom * (lum * d4), float3(0.0));
                } else if (s.material_id == 2u || s.temp_k > 0.0) {
                    BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, s.temp_k * D_spec);
                    rad_xyz = bb.xyz * max(s.emissive_scale, 1e-30);
                } else if (s.material_id >= 100u) {
                    // 16-band log-spaced spectral reflectance (+ optional 16-band Bruneton/Nishita atmosphere)
                    float3 light_dir = normalize(float3(0.55, 0.65, 0.52));
                    float  mu_sun    = dot(n_hit, light_dir);
                    float  ndotl     = max(mu_sun, 0.02);
                    uint   mat_slot  = (s.material_id >= 200u) ? (s.material_id - 200u) : (s.material_id - 100u);
                    float4 b03, b47, b811, b1215;
                    fetchMaterial16(materials_16band, mat_slot, b03, b47, b811, b1215);
                    float3 spec_xyz = integrateShifted16BandToXYZ(b03, b47, b811, b1215, D_spec, use_beaming);

                    if ((pc.flags & kRelFlagRichVisuals) != 0u) {
                        // Next-gen procedural continents, specular oceans, swirling cloud decks & night-side cities
                        // Computed in linear Rec.709 RGB and converted cleanly to CIE XYZ D65!
                        float  mu_view = max(-dot(n_hit, rd_eval), 0.001);
                        float  elev    = fbm3(n_hit * 3.2 + float3(float(i) * 4.1, 1.7, 2.3));
                        float  detail  = fbm3(n_hit * 10.5 + float3(2.9, float(i) * 2.3, 5.1));
                        float  cloud_n = fbm3(n_hit * 4.6 + float3(0.8 * elev, 3.2, -1.9));
                        float  clouds  = smoothstep(0.50, 0.78, cloud_n);

                        float3 surf_rgb;
                        float  ocean_mask = 0.0;
                        if (s.material_id >= 200u) {
                            // Terran / Ocean world: deep sapphire oceans, lush emerald-ochre continents, polar ice
                            ocean_mask = 1.0 - smoothstep(0.48, 0.53, elev);
                            float ice_cap = smoothstep(0.75, 0.90, abs(n_hit.y) + 0.12 * detail);
                            float3 ocean_c = float3(0.025, 0.075, 0.24);
                            float3 land_c  = lerp(float3(0.09, 0.19, 0.07), float3(0.38, 0.28, 0.16), detail);
                            surf_rgb = lerp(land_c, ocean_c, ocean_mask);
                            surf_rgb = lerp(surf_rgb, float3(0.72, 0.78, 0.86), ice_cap);
                        } else {
                            // Rust-terracotta / Canyon desert world with ridged strata
                            float strata = 0.5 + 0.5 * sin(elev * 20.0 + detail * 5.0);
                            float3 base_r = float3(0.42, 0.21, 0.11);
                            surf_rgb = lerp(base_r * 0.45, base_r * 1.25, strata * detail);
                            clouds *= 0.18;
                        }

                        // Ocean sun-glint GGX specular
                        float3 h_dir = normalize(light_dir - rd_eval);
                        float  glint = pow(max(dot(n_hit, h_dir), 0.0), 64.0) * ocean_mask * max(mu_sun, 0.0);

                        // Blend terrain + cloud deck (with subtle soft cloud shadow)
                        float  day_term = smoothstep(-0.12, 0.22, mu_sun) * max(mu_sun, 0.0);
                        float3 lit_rgb  = (surf_rgb * (1.0 - 0.35 * clouds) * (day_term * 1.15 + 0.008)
                                         + float3(1.0, 0.96, 0.90) * glint * 0.95)
                                         + float3(0.78, 0.82, 0.88) * (clouds * (day_term * 0.92 + 0.006));

                        // Twinkling golden night-side city lights on inhabited ocean worlds
                        if (s.material_id >= 200u && mu_sun < 0.04) {
                            float night_f = smoothstep(0.04, -0.20, mu_sun);
                            float city_h  = hash31(floor(n_hit * 54.0));
                            float city    = step(0.88, city_h) * (1.0 - ocean_mask) * (1.0 - clouds * 0.8);
                            lit_rgb += float3(1.10, 0.65, 0.18) * (city * night_f * 0.45);
                        }

                        // Delicate physical Rayleigh + Fresnel atmospheric limb glow
                        float3 surf_xyz = rgbToXyzD65(lit_rgb) * d4;
                        if (s.material_id >= 200u) {
                            float3 atmo_xyz = evaluateAtmosphere16Band(atmo_lut, mu_view, mu_sun, D_spec);
                            float  limb     = pow(1.0 - mu_view, 3.6) * smoothstep(-0.22, 0.40, mu_sun);
                            surf_xyz += atmo_xyz * 0.45 + rgbToXyzD65(float3(0.18, 0.48, 1.15)) * (limb * 0.85 * d4);
                        }
                        rad_xyz = surf_xyz;
                    } else {
                        float3 surf_xyz = spec_xyz * max(mu_sun, 0.06);
                        if (s.material_id >= 200u) {
                            float mu_view = -dot(n_hit, rd_eval);
                            float3 atmo_xyz = evaluateAtmosphere16Band(atmo_lut, mu_view, mu_sun, D_spec);
                            surf_xyz += atmo_xyz * 1.6;
                        }
                        rad_xyz = surf_xyz;
                    }
                } else {
                    float3 light_dir = normalize(float3(0.5, 0.7, 0.5));
                    float  ndotl     = max(dot(n_hit, light_dir), 0.12);
                    float3 base_alb  = s.albedo_xyz;

                    if (s.material_id == 1u || (pc.flags & kRelFlagSurfaceGridTex) != 0u) {
                        TextureGrads g = computeSphereEquirectGrads(
                            n_hit, rd_eval, t_world, s.radius, D_tot, pixel_angle);
                        float3 tex = surface_tex.SampleGrad(g.uv, g.ddx, g.ddy).rgb;
                        base_alb *= tex;
                    }
                    rad_xyz = base_alb * ndotl * d4;
                }
            }
        }
    }

    // 2. Static BVH8 TLAS (tlas_array[0], S_world beta_obj = 0)
    if (pc.scene_mode == 0u && pc.has_tlas != 0u) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
        RayDesc desc;
        desc.Origin    = ro;
        desc.Direction = rd;
        desc.TMin      = 1e-4;
        desc.TMax      = t_best;
        rq.TraceRayInline(tlas_array[0], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
        while (rq.Proceed()) {}

        if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            t_best        = rq.CommittedRayT();
            D_best        = D_obs;
            best_sph_idx  = -1;
            best_tau_emit = float(pc.t_obs_scene) - t_best;
            uint inst_id  = rq.CommittedInstanceID();
            uint prim_id  = rq.CommittedPrimitiveIndex();
            hit_id        = float(1000u + inst_id);
            edge_metric   = 0.25;

            float d4        = use_beaming ? (D_obs * D_obs * D_obs * D_obs) : 1.0;
            float3 p_hit    = ro + t_best * rd;
            uint face       = (prim_id / 2u) % 6u;
            float3 n_face   = (face == 0u) ? float3(0, 0, 1)
                            : (face == 1u) ? float3(0, 0, -1)
                            : (face == 2u) ? float3(1, 0, 0)
                            : (face == 3u) ? float3(-1, 0, 0)
                            : (face == 4u) ? float3(0, 1, 0)
                                           : float3(0, -1, 0);

            if ((pc.flags & kRelFlagRichVisuals) != 0u) {
                rad_xyz = shadeSciFiHullXYZ(p_hit, n_face, rd, normalize(float3(0.55, 0.65, 0.52)),
                                            float3(0.82, 0.92, 1.06), d4, inst_id);
            } else {
                float face_tint = 0.35 + 0.10 * float(prim_id % 6u);
                float3 albedo   = float3(0.95047, 1.00000, 1.08883) * face_tint;
                if ((pc.flags & kRelFlagSurfaceGridTex) != 0u) {
                    TextureGrads g = computePlanarSurfaceGrads(p_hit, n_face, rd, t_best, D_obs, pixel_angle);
                    albedo *= surface_tex.SampleGrad(g.uv, g.ddx, g.ddy).rgb;
                }
                rad_xyz = albedo * d4;
            }
        }
    }

    // 3. Moving kinematic BVH8 TLAS groups (S_obj single-ray Lorentz transform, up to 8 groups)
    if (pc.scene_mode == 0u && pc.moving_group_count > 0u) {
        uint gcount = min(pc.moving_group_count, 8u);
        for (uint g = 0u; g < gcount; ++g) {
            MovingTlasGroup grp = pc.moving_groups[g];
            ObjectFrameRay oray = transformRayToObjectFrame(
                ro, float(pc.t_obs_scene), rd,
                grp.x_obj0, grp.v_obj_hat, grp.beta_obj, grp.gamma_obj);

            if (!hitBoundingSphere(oray.o_obj, oray.d_obj, grp.bound_center, grp.bound_radius)) {
                continue;
            }

            RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
            RayDesc desc;
            desc.Origin    = oray.o_obj;
            desc.Direction = oray.d_obj;
            desc.TMin      = 1e-4;
            desc.TMax      = min(t_best * oray.kappa_obj, 1.0e18);

            uint slot = grp.tlas_slot;
            if      (slot == 1u) rq.TraceRayInline(tlas_array[1], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 2u) rq.TraceRayInline(tlas_array[2], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 3u) rq.TraceRayInline(tlas_array[3], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 4u) rq.TraceRayInline(tlas_array[4], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 5u) rq.TraceRayInline(tlas_array[5], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 6u) rq.TraceRayInline(tlas_array[6], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 7u) rq.TraceRayInline(tlas_array[7], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            else if (slot == 8u) rq.TraceRayInline(tlas_array[8], RAY_FLAG_FORCE_OPAQUE, 0xFF, desc);
            while (rq.Proceed()) {}

            if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float lam_obj   = rq.CommittedRayT();
                float lam_world = lam_obj / oray.kappa_obj;
                if (lam_world < t_best) {
                    t_best        = lam_world;
                    D_best        = D_obs / oray.kappa_obj;
                    best_sph_idx  = -1;
                    best_tau_emit = oray.t_obs_obj - lam_obj;
                    uint inst_id  = rq.CommittedInstanceID();
                    uint prim_id  = rq.CommittedPrimitiveIndex();
                    hit_id        = float(3000u + grp.custom_id_base + inst_id);
                    edge_metric   = 0.35;

                    float d4 = use_beaming ? (D_best * D_best * D_best * D_best) : 1.0;
                    if ((pc.flags & kRelFlagRichVisuals) != 0u) {
                        float3 p_obj = oray.o_obj + lam_obj * oray.d_obj;
                        uint face = (prim_id / 2u) % 6u;
                        float3 n_f = (face == 0u) ? float3(0, 0, 1)
                                   : (face == 1u) ? float3(0, 0, -1)
                                   : (face == 2u) ? float3(1, 0, 0)
                                   : (face == 3u) ? float3(-1, 0, 0)
                                   : (face == 4u) ? float3(0, 1, 0)
                                                  : float3(0, -1, 0);
                        rad_xyz = shadeSciFiHullXYZ(p_obj, n_f, oray.d_obj, normalize(float3(0.55, 0.65, 0.52)),
                                                    float3(1.15, 0.92, 0.68), d4, inst_id + 7u);
                    } else {
                        float face_tint = 0.45 + 0.08 * float(prim_id % 6u);
                        rad_xyz = float3(1.05, 0.92, 0.65) * face_tint * d4;
                    }
                }
            }
        }
    }

    // 4. Sky background: pure CMB monopole (scene_mode==1, Gate 4) or Planck octahedral CMB + GNILC dust (scene_mode==0)
    if (hit_id == 0.0) {
        float D_spec = use_doppler ? D_obs : 1.0;
        if (pc.scene_mode == 1u) {
            float t_cmb_app = pc.cmb_temp_k * D_spec;
            if (t_cmb_app >= 100.0) {
                BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, t_cmb_app);
                rad_xyz = bb.xyz;
            }
        } else {
            TextureGrads og = computeOctahedralSkyGrads(rd, D_obs, pixel_angle);
            float dT_cmb    = cmb_oct_map.SampleGrad(og.uv, og.ddx, og.ddy);
            float t_cmb_app = max(pc.cmb_temp_k + dT_cmb, 0.1) * D_spec;
            if (t_cmb_app >= 100.0) {
                BlackbodyXYZ bb = sampleBlackbodyLUT(blackbody_lut, t_cmb_app);
                rad_xyz += bb.xyz;
            }
            // Planck GNILC Galactic thermal dust (tau_353, T_dust, beta_dust, I_857)
            float4 dust      = dust_oct_map.SampleGrad(og.uv, og.ddx, og.ddy);
            float  t_dust_ap = dust.y * D_spec;
            if (t_dust_ap >= 100.0 && dust.x > 1e-7) {
                BlackbodyXYZ bbd = sampleBlackbodyLUT(blackbody_lut, t_dust_ap);
                rad_xyz += bbd.xyz * min(dust.x * 15.0, 1.0);
            }
        }
    }

    // 5. Calibrated sub-pixel point stars (Gate 2 Dead-Stop exact photometry)
    if (enable_point_stars && pc.scene_mode == 0u && pc.star_count > 0u) {
        float omega_px     = pixelSolidAngle(pixel_pos, pc);
        float inv_omega_px = 1.0 / max(omega_px, 1e-20);

        for (uint i = 0u; i < pc.star_count; ++i) {
            PointStar st = pc.stars[i];
            float3 to_star   = st.world_pos - ro;
            float  star_dist = length(to_star);
            if (star_dist <= 0.0 || (hit_id != 0.0 && star_dist >= t_best)) {
                continue;
            }
            float3 star_dir = to_star / star_dist;

            float3 c_fwd = normalize(float3(pc.f_para) * pc.v_hat_f32
                                   + float3(pc.f_p1)   * pc.e1_f32
                                   + float3(pc.f_p2)   * pc.e2_f32);
            float z_proj = dot(star_dir, c_fwd);
            if (z_proj <= 1e-6) {
                continue;
            }
            float3 c_r_scaled = float3(pc.r_para) * pc.v_hat_f32
                              + float3(pc.r_p1)   * pc.e1_f32
                              + float3(pc.r_p2)   * pc.e2_f32;
            float3 c_u_scaled = float3(pc.u_para) * pc.v_hat_f32
                              + float3(pc.u_p1)   * pc.e1_f32
                              + float3(pc.u_p2)   * pc.e2_f32;

            float nx_s = dot(star_dir, c_r_scaled) / (z_proj * pc.tan_half_fov_x * pc.tan_half_fov_x);
            float ny_s = dot(star_dir, c_u_scaled) / (z_proj * pc.tan_half_fov_y * pc.tan_half_fov_y);

            float sx = (nx_s * 0.5 + 0.5) * float(pc.width) - 0.5;
            float sy = (0.5 - ny_s * 0.5) * float(pc.height) - 0.5;

            int ix = int(round(sx));
            int iy = int(round(sy));
            if (int(floor(pixel_pos.x)) == ix && int(floor(pixel_pos.y)) == iy) {
                float D_spec     = use_doppler ? D_obs : 1.0;
                BlackbodyXYZ bb  = sampleBlackbodyLUT(blackbody_lut, st.teff_k * D_spec);
                float omega_star = 3.14159265358979323846 * st.angular_radius_rad * st.angular_radius_rad;
                rad_xyz += bb.xyz * (omega_star * inv_omega_px);
                hit_id   = float(2000u + i);
            }
        }
    }

    // 6. 1-pixel center reticle GPU probe (exact FP64, 1 thread per frame)
    if (is_center_probe && pc.probe != nullptr) {
        double2 ndc_d = double2(
            (pixel_pos.x / double(pc.width)) * 2.0 - 1.0,
            1.0 - (pixel_pos.y / double(pc.height)) * 2.0
        );
        BoostResultFP64 br64 = boostRayExactFP64(ndc_d, pc);

        double lam_d   = double(t_best);
        double d_tot_d = br64.doppler;
        double t_ret_d = pc.t_obs_scene - lam_d;
        double tau_d   = double(best_tau_emit);
        double rest_bol = 1.0;

        if (best_sph_idx >= 0) {
            AnalyticSphere s = pc.spheres[uint(best_sph_idx)];
            rest_bol = (s.rest_bol_flux > 0.0) ? double(s.rest_bol_flux) : 1.0;
            double3 c_d = double3(s.center_d_x, s.center_d_y, s.center_d_z);
            double t_hit_d;
            if (s.radius_d > 0.0 && intersectSphereFP64(double3(0.0), br64.d_rest, c_d, s.radius_d, t_hit_d)) {
                lam_d   = t_hit_d;
                t_ret_d = pc.t_obs_scene - t_hit_d;
                tau_d   = t_ret_d;
            }
        }

        double d2 = d_tot_d * d_tot_d;
        double bol_flux = (d2 * d2) * rest_bol;

        pc.probe[0].t_ret_scene     = t_ret_d;
        pc.probe[0].tau_emit_scene  = tau_d;
        pc.probe[0].lambda_world    = lam_d;
        pc.probe[0].doppler_total   = d_tot_d;
        pc.probe[0].bolometric_flux = bol_flux;
        pc.probe[0].linear_x        = rad_xyz.x;
        pc.probe[0].linear_y        = rad_xyz.y;
        pc.probe[0].linear_z        = rad_xyz.z;
        pc.probe[0].hit_id          = hit_id;
        pc.probe[0].valid           = 1u;
        pc.probe[0].pad0            = 0u;
    }

    TraceSampleResult out;
    out.finite_ok     = all(isfinite(rad_xyz)) && isfinite(D_best);
    out.rad_xyz       = out.finite_ok ? max(rad_xyz, float3(0.0)) : float3(0.0);
    out.t_best        = t_best;
    out.doppler_total = D_best;
    out.hit_id        = hit_id;
    out.edge_metric   = edge_metric;
    return out;
}
