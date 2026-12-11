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

float3 computeMeshNormalAndLocalPos(uint64_t mesh_table_bda, uint blas_id, uint prim_id,
                                    float2 bary, float3x4 obj_to_world, float3 rd, float3 p_world, out float3 p_obj_exact) {
    p_obj_exact = p_world;
    if (mesh_table_bda == 0ULL) {
        uint face = (prim_id / 2u) % 6u;
        return (face == 0u) ? float3(0, 0, 1)
             : (face == 1u) ? float3(0, 0, -1)
             : (face == 2u) ? float3(1, 0, 0)
             : (face == 3u) ? float3(-1, 0, 0)
             : (face == 4u) ? float3(0, 1, 0)
                            : float3(0, -1, 0);
    }
    MeshGeomEntry* tbl = (MeshGeomEntry*)mesh_table_bda;
    MeshGeomEntry  ge  = tbl[blas_id];
    float* verts = (float*)ge.vert_bda;
    uint*  idxs  = (uint*)ge.idx_bda;

    uint i0 = idxs[prim_id * 3u + 0u];
    uint i1 = idxs[prim_id * 3u + 1u];
    uint i2 = idxs[prim_id * 3u + 2u];
    float3 v0 = float3(verts[i0 * 3u + 0u], verts[i0 * 3u + 1u], verts[i0 * 3u + 2u]);
    float3 v1 = float3(verts[i1 * 3u + 0u], verts[i1 * 3u + 1u], verts[i1 * 3u + 2u]);
    float3 v2 = float3(verts[i2 * 3u + 0u], verts[i2 * 3u + 1u], verts[i2 * 3u + 2u]);
    // Exact barycentric object-space hit position for razor-sharp per-pixel armor seams, windows & glow!
    p_obj_exact = v0 * (1.0 - bary.x - bary.y) + v1 * bary.x + v2 * bary.y;

    float3 n_obj = normalize(cross(v1 - v0, v2 - v0));
    float3 n_w   = normalize(float3(
        dot(obj_to_world[0].xyz, n_obj),
        dot(obj_to_world[1].xyz, n_obj),
        dot(obj_to_world[2].xyz, n_obj)
    ));
    return (dot(n_w, rd) > 0.0) ? -n_w : n_w;
}

float3 shadeSciFiHullXYZ(float3 p_hit, float3 p_obj, float3 n_face, float3 rd, float3 light_dir,
                         float3 base_tint, float d4, uint inst_id) {
    uint mesh_kind = (inst_id >> 8u) & 0xFu; // 0 = Station/Gate, 1 = Starship, 2 = Asteroid
    float3 v_dir = -rd;
    float3 h_dir = normalize(light_dir + v_dir);
    float  ndotl = max(dot(n_face, light_dir), 0.03);
    float  ndoth = max(dot(n_face, h_dir), 0.0);
    float  ndotv = max(dot(n_face, v_dir), 0.001);

    // Craggy metallic-silicate Rocky Asteroid shading (mesh_kind == 2)
    if (mesh_kind == 2u) {
        float rock_n = fbm3(p_obj * 6.5 + float3(float(inst_id & 31u) * 2.3));
        float crater = smoothstep(0.60, 0.85, fbm3(p_obj * 14.0));
        float3 rock_rgb = lerp(float3(0.11, 0.10, 0.095), float3(0.28, 0.25, 0.22), rock_n)
                        * (1.0 - 0.35 * crater);
        float glint = pow(ndoth, 28.0) * smoothstep(0.68, 0.90, rock_n) * 0.25;
        return rgbToXyzD65(rock_rgb * (ndotl * 1.35 + 0.03) + float3(0.85, 0.82, 0.78) * glint * ndotl) * d4;
    }

    // Triplanar armor plate seams in object space (crisp on any rotated ship/station!)
    float2 uv = (abs(n_face.z) > 0.5) ? p_obj.xy
              : (abs(n_face.x) > 0.5) ? p_obj.zy : p_obj.xz;
    float2 g1 = abs(frac(uv * 3.5) - 0.5);
    float2 g2 = abs(frac(uv * 9.0) - 0.5);
    float  seam   = smoothstep(0.45, 0.495, max(g1.x, g1.y));
    float  micro  = smoothstep(0.46, 0.495, max(g2.x, g2.y));
    float  tile_h = hash31(float3(floor(uv * 3.5), float(inst_id & 31u)));

    // Sleek Elite-style Starship Hull (mesh_kind == 1): dark obsidian + pearl titanium + glowing blue fusion thrusters!
    if (mesh_kind == 1u) {
        bool is_engine = p_obj.z > 0.77 && abs(abs(p_obj.x) - 0.53) < 0.16 && abs(p_obj.y) < 0.16;
        bool is_canopy = (p_obj.y > 0.14) && (p_obj.z < -0.04) && (p_obj.z > -0.55) && (abs(p_obj.x) < 0.20);
        if (is_engine) {
            return rgbToXyzD65(float3(0.35, 1.35, 2.85)) * d4;
        }
        float3 hull_rgb = is_canopy
            ? float3(0.02, 0.05, 0.08)
            : lerp(float3(0.52, 0.52, 0.46), float3(0.79, 0.80, 0.73), tile_h) * (1.0 - 0.50 * seam);
        float band = abs(abs(p_obj.x) - (0.52 + 0.19*p_obj.z));
        if (!is_canopy && band < 0.075) hull_rgb = float3(0.81,0.19,0.048) * (1.0 - 0.45*seam);
        float rough = is_canopy ? 0.08 : lerp(0.20, 0.38, tile_h);
        float a2    = rough * rough;
        float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float spec  = (a2 / max(3.14159 * denom * denom, 1e-4)) * (is_canopy ? 0.65 : 0.32);
        float fres  = pow(1.0 - ndotv, 5.0);
        float3 col_rgb = hull_rgb * (ndotl * 1.45 + 0.08)
                       + (is_canopy ? float3(0.45, 0.85, 1.25) : float3(0.85, 0.92, 1.05)) * (spec * ndotl + fres * 0.24);
        // Wingtip navigation lights (port red, starboard cyan-green)
        if (abs(p_obj.x) > 1.02 && p_obj.y > 0.12) {
            col_rgb += (p_obj.x < 0.0) ? float3(1.8, 0.22, 0.12) : float3(0.18, 1.65, 0.85);
        }
        return rgbToXyzD65(col_rgb) * d4;
    }

    // Coriolis Mega-Station & Orbital Jump Gate (mesh_kind == 0)
    float3 metal_rgb = base_tint * (0.10 + 0.11 * tile_h) * (1.0 - 0.55 * seam - 0.20 * micro);
    float  rough = lerp(0.22, 0.44, tile_h);
    float  a2    = rough * rough;
    float  denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float  spec  = (a2 / max(3.14159 * denom * denom, 1e-4)) * 0.26;
    float  fres  = pow(1.0 - ndotv, 5.0);

    // Docking mail-slot / inner jump-gate coil glow + illuminated habitat windows
    float win_cell = hash31(float3(floor(uv * 11.0), float(inst_id & 15u) + 3.1));
    float win_mask = step(0.86, win_cell) * step(max(g2.x, g2.y), 0.25) * (1.0 - seam);
    float3 win_col = ((inst_id & 1u) == 0u) ? float3(0.25, 0.92, 1.45) : float3(1.45, 0.78, 0.22);

    float3 col_rgb = metal_rgb * (ndotl * 1.35 + 0.07) + float3(0.78, 0.88, 1.05) * (spec * ndotl + fres * 0.16);
    col_rgb += win_col * win_mask * 1.25;
    // Glowing inner warp-field emitter prongs on Jump Gate Ring
    if (length(p_obj.xy) < 0.91 && length(p_obj.xy) > 0.76 && abs(p_obj.z) < 0.08) {
        col_rgb += float3(0.22, 1.15, 1.85) * 1.35;
    }
    return rgbToXyzD65(col_rgb) * d4;
}

#include "../common/terrain_height.inc"

bool solidTerrain(uint material) {
    return material == 201u || material == 100u || material == 102u || material == 103u;
}

float terrainRadius(float3 n, AnalyticSphere s) {
    float h = reliefFraction(n.x,n.y,n.z,float(s.surface_seed & 1023u)*0.0371,
                             s.material_id == 201u ? 0.04 : -0.8);
    return s.radius + clamp(s.radius*0.0012,1.0,9.0) * h;
}

bool intersectTerrain(float3 ro, float3 rd, AnalyticSphere s, out float t, out float3 n) {
    float3 oc = s.center - ro;
    float along = dot(oc,rd);
    float3 perp = oc - along*rd;
    float perp2 = dot(perp,perp);
    float outer = s.radius + clamp(s.radius*0.0012,1.0,9.0);
    float disc = outer*outer - perp2;
    t = 0; n = float3(0);
    if (disc <= 0) return false;
    float halfChord = sqrt(disc);
    float start = max(0.0, along - halfChord);
    float end = along + halfChord;
    float baseDisc = s.radius*s.radius - perp2;
    if (baseDisc >= 0 && along-sqrt(baseDisc) > start)
        end = min(end,along-sqrt(baseDisc)+0.01);
    if (end <= start) return false;
    float lo = start;
    [loop] for (int i = 1; i <= 12; ++i) {
        float hi = lerp(start,end,float(i)/12.0);
        float3 p = (hi-along)*rd-perp;
        if (length(p) <= terrainRadius(normalize(p),s)) {
            [loop] for (int j = 0; j < 8; ++j) {
                float mid = 0.5*(hi+lo);
                p = (mid-along)*rd-perp;
                if (length(p) > terrainRadius(normalize(p),s)) lo = mid; else hi = mid;
            }
            t = hi;
            n = normalize((hi-along)*rd-perp);
            return true;
        }
        lo = hi;
    }
    return false;
}

float3 terrainOffset(uint seed) {
    return float3(seed & 255u, (seed >> 8u) & 255u, (seed >> 16u) & 255u) * 0.137;
}

float cloudCover(float3 n, float3 offset, float time) {
    float2 drift = float2(cos(time * 0.00523599), sin(time * 0.00523599));
    float3 p = n * 5.6 + offset + float3(drift.x, 0, drift.y);
    float bend = 0.93 * sin(n.y*7.0 + 1.6*noise3D(p)) + 1.1 * fbm3(p*0.74);
    float3 weather = p + float3(bend, -0.4*bend, 0.6*bend);
    float vapor = fbm3(weather) + 0.16*fbm3(weather*5.9) + 0.07*noise3D(weather*33);
    return smoothstep(0.46, 0.68, vapor);
}

// Intersect a separate vapor deck and bound the optical path by foreground geometry.
// Distances are local kilometers. The same sampling is used for primary rays and SSAA.
float3 shadeAtmosphere(float3 base, AnalyticSphere s, float3 ro, float3 rd,
                       float foreground, float time, float beaming) {
    float3 c = s.center - ro;
    float along = dot(c, rd);
    float3 perp = c - along * rd;
    float d2 = dot(perp, perp);
    // Optical density is concentrated in the lower shell; the exosphere can extend much farther.
    float height = min(s.atmosphere_km, s.radius * 0.014);
    float outer = s.radius + height;
    float disc = outer * outer - d2;
    if (disc <= 0.0) return base;
    float chord = sqrt(disc);
    float start = max(0.0, along - chord);
    float finish = min(foreground, along + chord);
    if (finish <= start) return base;
    float mid = 0.5 * (start + finish);
    float3 p = (mid - along) * rd - perp;
    // Integrate through the denser lower atmosphere, including rays looking up from the surface.
    float density = 0.0;
    [unroll] for (int layer = 0; layer < 4; ++layer) {
        float t = lerp(start, finish, (float(layer) + 0.5) * 0.25);
        density += 0.25 * exp(-5.3 * max(length((t-along)*rd-perp) - s.radius, 0.0) / height);
    }
    float tau = min(5.0, (finish - start) / height * density * 3.7);
    float light = smoothstep(-0.12, 0.42, dot(normalize(p), s.light_dir));
    float3 tint = s.material_id == 201u ? float3(0.20,0.46,0.95) : float3(0.77,0.40,0.18);
    float heightCos = abs(dot(normalize(p),rd));
    tint = lerp(float3(0.54,0.69,0.79),tint,smoothstep(0.02,0.45,heightCos));
    float3 sky = rgbToXyzD65(tint * (light * 0.90 + 0.001)) * beaming;
    float3 color = lerp(sky, base, exp(-tau));

    if (s.material_id != 201u && s.material_id != 206u) return color;
    float deck = s.radius + height * 0.09;
    float cloudDisc = deck * deck - d2;
    if (cloudDisc <= 0.0) return color;
    float halfChord = sqrt(cloudDisc);
    float t = along - halfChord;
    if (t <= 0.0) t = along + halfChord;
    if (t <= 0.0 || t >= foreground) return color;
    float3 n = normalize((t - along) * rd - perp);
    float3 seed = terrainOffset(s.surface_seed);
    float cloud = cloudCover(n, seed, time);
    float high_cloud = smoothstep(0.49, 0.68, fbm3(n * 14.0 + seed.zxy + float3(time * 0.0007, 2.0, -time * 0.0004)));
    cloud = saturate(cloud * 0.78 + high_cloud * 0.30);
    if (length(c) < 1.03 * s.radius) {
        float3 weather = n * (s.radius*0.11) + seed + float3(time*0.002,0,0);
        float moisture = fbm3(weather) + 0.24*fbm3(weather*3.7 + seed);
        cloud = smoothstep(0.48,0.70,moisture + 0.10*cloud);
    }
    float sun = smoothstep(-0.14,0.55,dot(n,s.light_dir));
    float silver = pow(saturate(dot(rd,s.light_dir)),12.0);
    float3 vaporColor = lerp(float3(0.91,0.94,0.99),float3(0.63,0.71,0.83),cloud);
    float3 wisps = rgbToXyzD65(vaporColor * (0.008 + sun*(0.84 + silver*0.4))) * beaming;
    return lerp(color, wisps, cloud * 0.88);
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
            // Thin dusty annulus, depth tested against every planet and the foreground BVH.
            if (s.material_id == 207u && (pc.flags & kRelFlagRichVisuals) != 0u) {
                float3 pole = normalize(float3(0.22,0.90,0.37));
                float denom = dot(rd,pole);
                float3 oc = (s.center - ro) / s.radius;
                if (abs(denom) > 1e-5 && length(oc) < 3500) {
                    float t = dot(oc,pole) / denom;
                    float3 ring = t*rd - oc;
                    float r = length(ring);
                    if (t > 0 && t*s.radius < t_best && r > 1.27 && r < 2.32 &&
                        (r < 1.93 || r > 1.99)) {
                        float bands = 0.55 + 0.20 * sin(r*96) + 0.10 * sin(r*281);
                        float shadow = dot(ring,s.light_dir) < 0 ?
                            smoothstep(0.95,1.04,length(cross(ring,s.light_dir))) : 1.0;
                        float d2 = D_obs * D_obs;
                        float3 dust = lerp(float3(0.27,0.21,0.16),float3(0.82,0.73,0.58),bands);
                        rad_xyz = rgbToXyzD65(dust * bands * (0.04 + 0.85 * shadow))
                                  * (use_beaming ? d2*d2 : 1.0);
                        t_best = t * s.radius;
                        hit_id = float(800u + i);
                        best_sph_idx = -1;
                        best_tau_emit = float(pc.t_obs_scene) - t_best;
                        D_best = D_obs;
                        edge_metric = 0.35;
                    }
                }
            }
            if (s.material_id >= 31u && s.material_id <= 33u) {
                // Object-space ellipsoids with their long axis aligned to local gravity.
                float3 up = s.albedo_xyz;
                float axial = s.material_id == 32u ? 4.1 : s.material_id == 33u ? 1.65 : 0.72;
                float3 o = ro - s.center;
                float3 oLocal = o + up * dot(o,up) * (1.0 / axial - 1.0);
                float3 dLocal = rd + up * dot(rd,up) * (1.0 / axial - 1.0);
                float invLen = rcp(length(dLocal));
                if (best_sph_idx >= 0 && t_best < 0.3 && solidTerrain(pc.spheres[best_sph_idx].material_id)) {
                    float3 ground = oLocal + t_best * dLocal;
                    float3 shadowRay = normalize(s.light_dir + up * dot(up,s.light_dir) * (1.0/axial-1.0));
                    float alongShadow = -dot(ground,shadowRay);
                    if (alongShadow > 0 && alongShadow < 0.09) {
                        float penumbra = 0.00012 + alongShadow * 0.012;
                        float edge = length(ground + alongShadow*shadowRay) - s.radius;
                        rad_xyz *= lerp(0.42,1.0,smoothstep(-penumbra,penumbra,edge));
                    }
                }
                float t;
                float3 normal;
                if (intersectSphereStable(oLocal, dLocal * invLen, float3(0), s.radius, t, normal)
                    && t * invLen < t_best) {
                    // Clip outcrop corners into fracture planes with a seeded orientation.
                    if (s.material_id == 31u) {
                        float3 d = dLocal*invLen;
                        float exitT = t + max(0.0,-2.0*dot(oLocal + d*t,d));
                        float3 facet = normalize(terrainOffset(s.surface_seed) - float3(16,13,12) + 0.1);
                        [unroll] for (int k=0; k<4; ++k) {
                            float denom = dot(facet,d);
                            float gap = s.radius*(0.61 + 0.05*k) - dot(facet,oLocal);
                            if (abs(denom) < 1e-7) { if (gap < 0) exitT = -1; }
                            else if (denom < 0 && gap/denom > t) { t = gap/denom; normal = facet; }
                            else if (denom > 0) exitT = min(exitT,gap/denom);
                            facet = normalize(facet.yzx * float3(-1.0,1.0,-1.0) + float3(0.15,0.27,-0.12));
                        }
                        if (t > exitT || t*invLen >= t_best) continue;
                    }
                    if (s.material_id == 33u) {
                        // Trace through the outer ellipsoid to irregular clumps of foliage.
                        float3 d = dLocal*invLen;
                        float3 surface = (oLocal + d*t) / s.radius;
                        float chord = max(0.0,-2.0*dot(surface,d));
                        float3 seed = terrainOffset(s.surface_seed);
                        bool leafHit = false;
                        [loop] for (int sample=0;sample<8;++sample) {
                            float depth = chord * (float(sample)+0.3) / 8.0;
                            float3 q = surface + d*depth;
                            float leafMass = noise3D(q*5.2 + seed) + 0.36*noise3D(q*17.0 + seed.yzx);
                            if (length(q) < 0.64 + 0.37*leafMass) {
                                t += depth*s.radius;
                                normal = normalize(q + 0.26*float3(noise3D(q*9+seed),leafMass,noise3D(q*8+seed.zyx)) - 0.16);
                                leafHit = true;
                                break;
                            }
                        }
                        if (!leafHit || t*invLen >= t_best) continue;
                    }
                    t_best = t * invLen;
                    float grain = noise3D(normal * 16.0 + terrainOffset(s.surface_seed));
                    float3 color = s.material_id == 31u ? float3(0.36,0.31,0.25) :
                                   s.material_id == 32u ? float3(0.21,0.12,0.064) : lerp(float3(0.053,0.14,0.045),float3(0.24,0.39,0.105),smoothstep(0.25,0.70,grain));
                    float3 n = normalize(normal + up * dot(up,normal) * (1.0 / axial - 1.0));
                    rad_xyz = rgbToXyzD65(color * (0.64 + 0.55*grain) * (0.19 + max(dot(n,s.light_dir),0.0)));
                    hit_id = float(1u + i);
                    best_sph_idx = -1;
                    best_tau_emit = float(pc.t_obs_scene) - t_best;
                    edge_metric = 0.7;
                }
                continue;
            }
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
                bool closeTerrain = (pc.flags & kRelFlagRichVisuals) != 0u && solidTerrain(s.material_id) &&
                                    length(s.center-ro) < 1.08*s.radius;
                bool intersects = closeTerrain ? intersectTerrain(ro,rd,s,t_world,n_hit)
                    : intersectSphereStable(ro, rd, s.center, s.radius, t_world, n_hit);
                if (intersects) {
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
                    float  t_anim  = pc.visual_time_s * 0.08;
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
                    float3 light_dir = (pc.flags & kRelFlagRichVisuals) != 0u
                        ? s.light_dir : normalize(float3(0.55, 0.65, 0.52));
                    float  mu_sun    = dot(n_hit, light_dir);
                    float  ndotl     = max(mu_sun, 0.02);
                    uint   mat_slot  = (s.material_id >= 200u) ? (s.material_id - 200u) : (s.material_id - 100u);
                    float4 b03, b47, b811, b1215;
                    fetchMaterial16(materials_16band, mat_slot, b03, b47, b811, b1215);
                    float3 spec_xyz = integrateShifted16BandToXYZ(b03, b47, b811, b1215, D_spec, use_beaming);

                    if ((pc.flags & kRelFlagRichVisuals) != 0u) {
                        // Next-gen procedural continents, specular oceans, swirling cloud decks, night cities
                        // + Adaptive Close-Range Surface Detail when entering planetary orbit & atmosphere!
                        float  mu_view = max(-dot(n_hit, rd_eval), 0.001);
                        float3 offset = terrainOffset(s.surface_seed);
                        float continent = continentField(n_hit.x,n_hit.y,n_hit.z,float(s.surface_seed & 1023u)*0.0371);
                        float macro_relief = reliefFraction(n_hit.x, n_hit.y, n_hit.z,
                                                              float(s.surface_seed & 1023u)*0.0371, 0.04);
                        float elev = saturate(0.24 + 0.72 * (continent - 0.04) + 0.23 * macro_relief);
                        float detail = fbm3(n_hit * 13.0 + offset.zyx);
                        float footprint = max(t_world * pixel_angle / s.radius, 1e-8);
                        float close = 1.0 - smoothstep(0.0004, 0.005, footprint);
                        float ridge = 1.0 - abs(2.0 * detail - 1.0);
                        float fine = fbm3(n_hit * 32.0 + offset);
                        if (close > 0.01)
                            fine = noise3D(n_hit * 780.0 + offset);
                        elev += close * 0.045 * (fine - 0.5);
                        float3 surf_rgb;
                        float ocean_mask = 0;
                        float clouds = 0;
                        if (s.material_id == 201u) {
                            ocean_mask = 1.0 - smoothstep(0.033, 0.052, continent);
                            float ice = smoothstep(0.76, 0.91, abs(n_hit.y) + 0.12 * detail);
                            float shallows = smoothstep(0.41, 0.49, elev);
                            float3 water = lerp(float3(0.011,0.041,0.15), float3(0.035,0.33,0.35), shallows);
                            float latitude = abs(n_hit.y);
                            float climate = saturate(0.58 + 0.22 * sin(n_hit.x * 8.0 + n_hit.z * 5.0 + offset.x)
                                                     + 0.18 * fbm3(n_hit * 4.7 + offset.yzx));
                            float wetness = smoothstep(0.29, 0.68, detail + 0.10 * (1.0-latitude));
                            float tropical = smoothstep(0.05, 0.42, 1.0 - latitude) * (1.0 - climate * 0.48);
                            float desert = smoothstep(0.55, 0.86, climate) * smoothstep(0.04, 0.45, 1.0 - latitude);
                            float tundra = smoothstep(0.58, 0.91, latitude);
                            float3 grass = lerp(float3(0.30,0.25,0.095), float3(0.043,0.19,0.055), wetness);
                            grass = lerp(grass, float3(0.035,0.27,0.11), tropical * 0.72);
                            grass = lerp(grass, float3(0.56,0.34,0.12), desert * 0.78);
                            grass = lerp(grass, float3(0.47,0.51,0.42), tundra * 0.82);
                            grass *= 0.65 + 0.7 * fine;
                            if (footprint < 0.00012) {
                                float clumps = fbm3(n_hit * (s.radius*1.6) + offset);
                                grass = lerp(grass*0.68,grass*1.32,smoothstep(0.25,0.61,clumps));
                            }
                            float3 shore = lerp(float3(0.57,0.47,0.27),grass,smoothstep(0.49,0.53,elev));
                            float peaks = smoothstep(0.60,0.79,elev + ridge*0.045);
                            float3 land = lerp(shore,float3(0.32,0.29,0.25)*(0.5+ridge),peaks);
                            float mountain = smoothstep(0.56, 0.86, macro_relief + ridge * 0.08);
                            land = lerp(land, float3(0.21,0.24,0.20) * (0.72 + 0.42 * ridge), mountain * 0.72);
                            land = lerp(land, grass, smoothstep(0.50, 0.57, elev));
                            float snow = smoothstep(0.68, 0.92, latitude + elev * 0.18);
                            land = lerp(land, float3(0.84,0.87,0.88), snow * smoothstep(0.50, 0.76, elev));
                            surf_rgb = lerp(lerp(land,water,ocean_mask),float3(0.78,0.85,0.91),ice);
                            ocean_mask *= 1.0 - ice;
                            float deck = cloudCover(n_hit, offset, pc.visual_time_s);
                            surf_rgb *= 1.0 - 0.28 * deck;
                            if (i != pc.atmosphere_index) clouds = deck;
                        } else if (s.material_id >= 204u && s.material_id <= 207u) {
                            float bands = sin(n_hit.y * 36.0 + 2.2 * detail + 0.7 * sin(n_hit.x*7.0));
                            float storms = smoothstep(0.57,0.78,fbm3(n_hit*8.0 + offset + bands*0.2));
                            float3 deep = s.material_id == 205u ? float3(0.045,0.18,0.36) : float3(0.37,0.19,0.085);
                            float3 veil = s.material_id == 205u ? float3(0.19,0.63,0.72) : float3(0.88,0.75,0.53);
                            surf_rgb = lerp(deep,veil,saturate(0.5 + bands*0.28 + storms*0.46));
                        } else {
                            float strata = 0.55 + 0.32 * sin(elev*24.0 + detail*6.0) + 0.21 * fine;
                            float3 rock = s.material_id == 100u ? float3(0.29,0.28,0.27) :
                                          s.material_id == 103u ? float3(0.52,0.70,0.81) : float3(0.51,0.22,0.09);
                            surf_rgb = rock * strata;
                        }

                        if (solidTerrain(s.material_id) && t_world < 2.5) {
                            // Anchor meter-scale regolith and plant cover to the planet, with distance filtering.
                            float3 groundKm = n_hit * s.radius;
                            float3 patch = fmod(groundKm, 32.0);
                            float grains = fbm3(patch * 210.0 + offset);
                            float bands = noise3D(patch * 36.0 + offset.yxz);
                            float gravel = noise3D(patch * 1900.0 + offset.zxy);
                            float localDetail = lerp(1.0, 0.44 + grains*0.97 + bands*0.42, 1.0 - ocean_mask);
                            localDetail += (gravel-0.5)*0.35 * (1.0 - smoothstep(0.045,0.23,t_world));
                            surf_rgb *= lerp(localDetail,1.0,smoothstep(0.45,2.5,t_world));
                        }
                        // Ocean sun-glint GGX specular
                        float3 h_dir = (light_dir - rd_eval) / max(length(light_dir - rd_eval), 1e-6);
                        float  glint = pow(max(dot(n_hit, h_dir), 0.0), 64.0) * ocean_mask * max(mu_sun, 0.0);

                        // Blend terrain + cloud deck (with subtle soft cloud shadow)
                        if (solidTerrain(s.material_id) && t_world < s.radius*0.15) {
                            float3 tx = normalize(cross(n_hit, abs(n_hit.y)<0.98 ? float3(0,1,0) : float3(1,0,0)));
                            float3 ty = cross(n_hit,tx);
                            float eps = 0.00018;
                            float r0 = terrainRadius(n_hit,s);
                            float dx = terrainRadius(normalize(n_hit+eps*tx),s)-r0;
                            float dy = terrainRadius(normalize(n_hit+eps*ty),s)-r0;
                            float3 normal = normalize(n_hit - (tx*dx+ty*dy)/(eps*s.radius));
                            mu_sun = dot(normal,light_dir);
                        }
                        float  day_term = smoothstep(-0.12, 0.22, mu_sun) * max(mu_sun, 0.0);
                        float3 lit_rgb  = (surf_rgb * (1.0 - 0.35 * clouds) * (day_term * 1.15 + 0.008)
                                         + float3(1.0, 0.96, 0.90) * glint * 0.95)
                                         + float3(0.78, 0.82, 0.88) * (clouds * (day_term * 0.92 + 0.006));
                        if (s.atmosphere_km > 0.0) {
                            float horizon_haze = 1.0 - exp(-t_world / max(18.0, s.atmosphere_km * 0.42));
                            float3 haze_rgb = s.material_id == 201u
                                ? float3(0.23, 0.52, 0.82)
                                : float3(0.64, 0.40, 0.24);
                            lit_rgb = lerp(lit_rgb, haze_rgb * (0.55 + 0.45 * day_term), horizon_haze * 0.24);
                        }

                        // Twinkling golden night-side city lights on inhabited ocean worlds
                        if ((s.surface_seed & 0x80000000u) != 0u && mu_sun < 0.04) {
                            float night_f = smoothstep(0.04, -0.20, mu_sun);
                            float city_h  = noise3D(n_hit*1024.0+offset) * smoothstep(0.41,0.62,detail);
                            float city    = smoothstep(0.62,0.85,city_h) * (1.0 - ocean_mask) * (1.0 - clouds * 0.8);
                            lit_rgb += float3(1.10, 0.65, 0.18) * (city * night_f * 0.13);
                        }

                        // Delicate physical Rayleigh + Fresnel atmospheric limb glow
                        float3 surf_xyz = rgbToXyzD65(lit_rgb) * d4;
                        if (s.material_id >= 200u) {
                            float3 atmo_xyz = evaluateAtmosphere16Band(atmo_lut, mu_view, mu_sun, D_spec);
                            float  limb     = pow(1.0 - mu_view, 3.6) * smoothstep(-0.22, 0.40, mu_sun);
                            if (i != pc.atmosphere_index)
                                surf_xyz += min(atmo_xyz,float3(1.0)) * (limb*0.06)
                                    + rgbToXyzD65(float3(0.18,0.48,1.15)) * (limb*0.2*d4);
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
            uint blas_id    = (inst_id >> 12u) & 0xFu;
            float3 p_obj;
            float3 n_face   = computeMeshNormalAndLocalPos(
                pc.mesh_table_bda, blas_id, prim_id, rq.CommittedTriangleBarycentrics(),
                rq.CommittedObjectToWorld3x4(), rd, p_hit, p_obj);

            if ((pc.flags & kRelFlagRichVisuals) != 0u) {
                rad_xyz = shadeSciFiHullXYZ(p_hit, p_obj, n_face, rd, normalize(float3(0.55, 0.65, 0.52)),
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
                        float3 p_obj_w = oray.o_obj + lam_obj * oray.d_obj;
                        uint   blas_id = (inst_id >> 12u) & 0xFu;
                        float3 p_obj;
                        float3 n_f = computeMeshNormalAndLocalPos(
                            pc.mesh_table_bda, blas_id, prim_id, rq.CommittedTriangleBarycentrics(),
                            rq.CommittedObjectToWorld3x4(), oray.d_obj, p_obj_w, p_obj);
                        rad_xyz = shadeSciFiHullXYZ(p_obj_w, p_obj, n_f, oray.d_obj, normalize(float3(0.55, 0.65, 0.52)),
                                                    float3(1.10, 0.96, 0.82), d4, inst_id);
                    } else {
                        float face_tint = 0.45 + 0.08 * float(prim_id % 6u);
                        rad_xyz = float3(1.05, 0.92, 0.65) * face_tint * d4;
                    }
                }
            }
        }
    }

    // 4. Sky background: pure CMB monopole (scene_mode==1, Gate 4) or Planck octahedral CMB + GNILC dust (scene_mode==0)
    if (hit_id == 0.0 && pc.space_visibility > 0.0) {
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

    if (hit_id == 0.0) rad_xyz *= pc.space_visibility;
    if ((pc.flags & kRelFlagRichVisuals) != 0u && pc.atmosphere_index < pc.sphere_count) {
        float d2 = D_obs * D_obs;
        rad_xyz = shadeAtmosphere(rad_xyz, pc.spheres[pc.atmosphere_index], ro, rd, t_best,
                                  pc.visual_time_s, use_beaming ? d2 * d2 : 1.0);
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
                rad_xyz += bb.xyz * (omega_star * inv_omega_px * pc.space_visibility);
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
            bool terrainHit = (pc.flags & kRelFlagRichVisuals) != 0u && solidTerrain(s.material_id) &&
                              length(s.center-ro) < 1.08*s.radius;
            if (!terrainHit && s.radius_d > 0.0 && intersectSphereFP64(double3(pc.cam_origin), br64.d_rest, c_d, s.radius_d, t_hit_d)) {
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
