import passes.bloom_common;

struct CockpitPC {
    float3 head_fwd;          // Camera forward in ship-local cabin coordinates
    uint   width;
    float3 head_right;        // Camera right in ship-local cabin coordinates
    uint   height;
    float3 head_up;           // Camera up in ship-local cabin coordinates
    float  tan_half_fov_x;
    float3 head_eye_pos;      // Pilot eye position in ship-local meters (incl. G-force recoil + vibration)
    float  tan_half_fov_y;
    float3 vel_in_ship;       // Normalized relativistic velocity vector in ship-local coordinates
    float  beta;
    float  gamma;
    float  throttle_rt;       // 0..1 forward main drive
    float  brake_lt;          // 0..1 retro-thrusters
    float  time_s;
    float  ship_roll;
    float  ship_pitch;
    float  rcs_yaw;
    uint   flags;             // bit0: enable 3D cockpit, bit1: enable warp dust streaks, bit2: uncoupled drift
    float  reentry_heat;      // 0..1 blazing orange atmospheric re-entry plasma on canopy & struts
    float  laser_fire;        // 0..1 twin wing pulse-laser bolts & muzzle flash
    float  scan_wave;         // 0..1 expanding cyan holographic discovery scanner pulse
    float  fuel_scoop;        // 0..1 golden solar plasma shimmer when scooping near Helios Prime
};

[[vk::binding(0, 0)]] RWTexture2D<float4>             io_linear_xyz;
[[vk::binding(1, 0)]] StructuredBuffer<ExposureState> exposure_buf;

[[vk::push_constant]] CockpitPC pc;

float3 rec709ToXyz(float3 rgb) {
    return float3(
        0.4124564 * rgb.r + 0.3575761 * rgb.g + 0.1804375 * rgb.b,
        0.2126729 * rgb.r + 0.7151522 * rgb.g + 0.0721750 * rgb.b,
        0.0193339 * rgb.r + 0.1191920 * rgb.g + 0.9503041 * rgb.b
    );
}

float hash21(float2 p) {
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float hash31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

float sdBox(float3 p, float3 b, float r) {
    float3 q = abs(p) - b;
    return length(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sdCapsule(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a;
    float3 ba = b - a;
    float  h  = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

float2x2 rot2(float a) {
    float c = cos(a), s = sin(a);
    return float2x2(c, -s, s, c);
}

// Material IDs:
// 1 = Brushed Aerospace Titanium Struts / Frame
// 2 = Matte Carbon-Composite Bridge Deck & Console Housings
// 3 = Center Relativistic Drive Holographic MFD
// 4 = Left Tactical Radar / Attitude Holographic MFD
// 5 = Right Temporal / Reactor Holographic MFD
// 6 = Recessed Fiber-Optic Accent Trim LED
// 7 = Metallic Anodized Throttle / Flight Stick
struct MapHit {
    float d;
    int   mat;
};

MapHit opUnion(MapHit a, MapHit b) {
    return (a.d < b.d) ? a : b;
}

MapHit mapCockpit(float3 p) {
    float3 ps = float3(abs(p.x), p.y, p.z);

    // 1. Wide Panoramic Swept Aerospace Titanium Canopy Frame (leaves ~80% clear space view!)
    float d_ap_lo   = sdCapsule(ps, float3(0.98, -0.38, -1.04), float3(0.86, 0.28, -1.08), 0.026);
    float d_ap_hi   = sdCapsule(ps, float3(0.86,  0.28, -1.08), float3(0.64, 0.72, -0.84), 0.024);
    float d_apillar = smin(d_ap_lo, d_ap_hi, 0.045);

    // Side cockpit B-pillars & rails (revealed cleanly when pilot turns head with Right Stick!)
    float d_bpillar   = sdCapsule(ps, float3(1.08, -0.45, -0.22), float3(0.88, 0.68, -0.16), 0.038);
    float d_side_rail = sdCapsule(ps, float3(0.98, -0.38, -1.04), float3(1.08, -0.42, 0.35), 0.040);
    float d_top_rail  = sdCapsule(ps, float3(0.64,  0.72, -0.84), float3(0.88, 0.68, -0.16), 0.030);

    // Sleek, thin beveled overhead canopy arch
    float3 p_arch = p - float3(0.0, 0.735 - 0.025 * abs(p.x), -0.84 - 0.06 * cos(p.x * 2.0));
    float d_overhead = sdBox(p_arch, float3(0.70, 0.024, 0.075), 0.012);
    float d_ceiling  = sdBox(p - float3(0.0, 0.79, -0.12), float3(0.96, 0.035, 0.62), 0.02);

    float d_struts = smin(d_apillar, d_overhead, 0.032);
    d_struts = smin(d_struts, d_side_rail, 0.03);
    d_struts = smin(d_struts, d_top_rail, 0.028);
    d_struts = min(d_struts, min(d_bpillar, d_ceiling));

    // Side armored hull skirts below side windows
    float d_side_wall = sdBox(ps - float3(1.12, -0.66, -0.30), float3(0.07, 0.28, 0.85), 0.02);
    d_struts = smin(d_struts, d_side_wall, 0.035);

    MapHit res;
    res.d   = d_struts;
    res.mat = 1;

    // Fine recessed cyan/amber fiber-optic edge strip along inner face of A-pillars & arch
    float d_strip = sdCapsule(ps, float3(0.955, -0.35, -1.025), float3(0.838, 0.275, -1.065), 0.0045);
    d_strip = min(d_strip, sdCapsule(ps, float3(0.838, 0.275, -1.065), float3(0.622, 0.705, -0.828), 0.0042));
    MapHit strip_hit = { d_strip, 6 };
    res = opUnion(res, strip_hit);

    // 2. Sculpted Low-Profile Sloped Bridge Deck & Beveled Console Housings
    float dash_z = -1.16 + 0.14 * p.x * p.x;
    float3 p_deck = p - float3(0.0, -0.495 - 0.025 * abs(p.x), dash_z + 0.18);
    p_deck.yz = mul(rot2(-0.18), p_deck.yz);
    float d_deck = sdBox(p_deck, float3(1.04, 0.075, 0.36), 0.022);

    // Thin sculpted metallic MFD monitor frames rising cleanly above the deck, tilted UP toward pilot's eyes!
    float3 p_c_bez = p - float3(0.0, -0.345, -1.045);
    p_c_bez.yz = mul(rot2(0.28), p_c_bez.yz);
    float d_c_bez = sdBox(p_c_bez, float3(0.244, 0.100, 0.014), 0.008);

    float3 p_s_bez = ps - float3(0.475, -0.340, -0.975);
    p_s_bez.xz = mul(rot2(0.32), p_s_bez.xz);
    p_s_bez.yz = mul(rot2(0.26), p_s_bez.yz);
    float d_s_bez = sdBox(p_s_bez, float3(0.184, 0.090, 0.013), 0.008);

    float d_dash = smin(d_deck, d_c_bez, 0.016);
    d_dash = smin(d_dash, d_s_bez, 0.016);
    MapHit dash_hit = { d_dash, 2 };
    res = opUnion(res, dash_hit);

    // 3. Three Prominent Glowing 3D Holographic MFD Screens proud of bezel front face (Center=3, Left=4, Right=5)
    float3 p_c_scr = p - float3(0.0, -0.342, -1.022);
    p_c_scr.yz = mul(rot2(0.28), p_c_scr.yz);
    MapHit c_scr_hit = { sdBox(p_c_scr, float3(0.228, 0.086, 0.008), 0.002), 3 };
    res = opUnion(res, c_scr_hit);

    float3 p_l_scr = p - float3(-0.470, -0.337, -0.952);
    p_l_scr.xz = mul(rot2(-0.32), p_l_scr.xz);
    p_l_scr.yz = mul(rot2(0.26), p_l_scr.yz);
    MapHit l_scr_hit = { sdBox(p_l_scr, float3(0.170, 0.077, 0.008), 0.002), 4 };
    res = opUnion(res, l_scr_hit);

    float3 p_r_scr = p - float3(0.470, -0.337, -0.952);
    p_r_scr.xz = mul(rot2(0.32), p_r_scr.xz);
    p_r_scr.yz = mul(rot2(0.26), p_r_scr.yz);
    MapHit r_scr_hit = { sdBox(p_r_scr, float3(0.170, 0.077, 0.008), 0.002), 5 };
    res = opUnion(res, r_scr_hit);

    // 4. Articulated Left Throttle Lever (moves physically with RT / LT!) & Right Flight Stick Top
    float thr_ang = (pc.throttle_rt - pc.brake_lt * 0.7) * 0.45;
    float3 thr_base = float3(-0.70, -0.52, -0.68);
    float3 thr_tip  = thr_base + float3(0.0, 0.16 * cos(thr_ang), -0.16 * sin(thr_ang));
    float  d_thr    = smin(sdCapsule(p, thr_base, thr_tip, 0.012),
                           sdBox(p - thr_tip, float3(0.052, 0.018, 0.024), 0.008), 0.008);
    MapHit thr_hit  = { d_thr, 7 };
    res = opUnion(res, thr_hit);

    return res;
}

float3 calcNormal(float3 p) {
    const float e = 0.0016;
    float2 k = float2(1.0, -1.0);
    return normalize(
        k.xyy * mapCockpit(p + k.xyy * e).d +
        k.yyx * mapCockpit(p + k.yyx * e).d +
        k.yxy * mapCockpit(p + k.yxy * e).d +
        k.xxx * mapCockpit(p + k.xxx * e).d
    );
}

float calcAO(float3 p, float3 n) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 0; i < 3; ++i) {
        float h = 0.016 + 0.048 * float(i);
        float d = mapCockpit(p + h * n).d;
        occ += (h - d) * sca;
        sca *= 0.62;
    }
    return clamp(1.0 - 2.8 * occ, 0.14, 1.0);
}

// Center Relativistic Drive & Doppler Spectrum MFD
float3 evalCenterMfd(float3 p) {
    float3 q = p - float3(0.0, -0.342, -1.022);
    q.yz = mul(rot2(0.28), q.yz);
    float2 uv = q.xy / float2(0.228, 0.086);
    float2 a  = abs(uv);

    float3 col   = float3(0.010, 0.026, 0.044);
    float3 theme = lerp(float3(0.14, 0.90, 1.25), float3(0.55, 0.72, 1.85), clamp(pc.beta * 1.1, 0.0, 1.0));
    if (pc.brake_lt > 0.08) {
        theme = lerp(theme, float3(1.55, 0.62, 0.14), pc.brake_lt);
    }

    float border = smoothstep(0.90, 0.96, max(a.x, a.y));
    col += theme * border * 0.95;

    float2 grid = abs(frac(uv * float2(7.0, 3.0)) - 0.5);
    col += theme * smoothstep(0.475, 0.50, max(grid.x, grid.y)) * 0.12;

    // Top: Segmented Relativistic Velocity / Rapidity Plasma Arc Bar
    if (uv.y > 0.18 && uv.y < 0.76 && a.x < 0.88) {
        float t_bar = (uv.x + 0.88) / 1.76;
        float seg   = step(0.16, frac(t_bar * 24.0));
        float fill  = smoothstep(0.0, 0.02, clamp(pc.beta, 0.0, 1.0) - t_bar);
        float3 bar_c = lerp(float3(0.15, 0.95, 1.15), float3(0.85, 0.42, 1.95), t_bar);
        col += bar_c * seg * (0.10 + 1.85 * fill);
    }

    // Middle: Live Relativistic Field Waveform
    if (uv.y > -0.68 && uv.y < 0.10 && a.x < 0.88) {
        float freq = 8.0 + pc.beta * 24.0 + pc.throttle_rt * 14.0;
        float amp  = 0.14 + 0.18 * pc.throttle_rt + 0.16 * pc.beta;
        float wy   = -0.28 + amp * sin(uv.x * freq - pc.time_s * (4.0 + 12.0 * pc.beta))
                           * cos(uv.x * 3.0 + pc.time_s * 1.6);
        col += theme * exp(-abs(uv.y - wy) * 32.0) * 1.75;
    }

    // Bottom: RT Forward / LT Retro Thrust Bars
    if (uv.y < -0.70 && uv.y > -0.90 && a.x < 0.88) {
        float thr_bar = (uv.x >= 0.0) ? step(uv.x / 0.88, pc.throttle_rt) : 0.0;
        float brk_bar = (uv.x <  0.0) ? step(-uv.x / 0.88, pc.brake_lt)   : 0.0;
        col += float3(0.18, 1.25, 1.60) * thr_bar * 1.65;
        col += float3(1.65, 0.62, 0.14) * brk_bar * 1.65;
    }

    float scan = 0.88 + 0.12 * sin(uv.y * 88.0 + pc.time_s * 3.0);
    return col * scan;
}

// Left Tactical Radar & Artificial Horizon MFD
float3 evalLeftMfd(float3 p) {
    float3 q = p - float3(-0.470, -0.337, -0.952);
    q.xz = mul(rot2(-0.32), q.xz);
    q.yz = mul(rot2(0.26), q.yz);
    float2 uv = q.xy / float2(0.170, 0.077);
    float2 sc = float2(uv.x * 1.75, uv.y);
    float  r  = length(sc);

    float3 col  = float3(0.010, 0.024, 0.038);
    float3 cyan = float3(0.16, 0.95, 1.25);
    col += cyan * smoothstep(0.90, 0.96, max(abs(uv.x), abs(uv.y))) * 0.85;

    float rings = smoothstep(0.045, 0.0, abs(r - 0.30))
                + smoothstep(0.045, 0.0, abs(r - 0.58))
                + smoothstep(0.045, 0.0, abs(r - 0.85));
    col += cyan * rings * 0.72;

    float2 rot_sc = mul(rot2(-pc.ship_roll), sc);
    float horiz   = smoothstep(0.045, 0.0, abs(rot_sc.y - pc.ship_pitch * 0.25)) * step(r, 0.84);
    col += float3(0.32, 1.35, 0.78) * horiz * 1.05;

    float ang   = atan2(sc.y, sc.x);
    float sweep = frac((ang + pc.time_s * 1.8) / 6.2831853);
    col += cyan * pow(sweep, 6.5) * step(r, 0.85) * 0.65;

    float2 v_blip = clamp(float2(pc.vel_in_ship.x, pc.vel_in_ship.y) * 1.1, float2(-0.75), float2(0.75));
    col += float3(1.55, 0.95, 0.22) * exp(-length(sc - v_blip) * 16.0) * 1.55;

    return col * (0.90 + 0.10 * sin(uv.y * 80.0));
}

// Right Temporal Dilation & Reactor Telemetry MFD
float3 evalRightMfd(float3 p) {
    float3 q = p - float3(0.470, -0.337, -0.952);
    q.xz = mul(rot2(0.32), q.xz);
    q.yz = mul(rot2(0.26), q.yz);
    float2 uv = q.xy / float2(0.170, 0.077);

    float3 col  = float3(0.012, 0.022, 0.038);
    float3 cyan = float3(0.20, 0.92, 1.28);
    float3 amb  = float3(1.45, 0.78, 0.20);
    col += cyan * smoothstep(0.90, 0.96, max(abs(uv.x), abs(uv.y))) * 0.85;

    if (abs(uv.x) < 0.84 && abs(uv.y) < 0.78) {
        float u01   = (uv.x + 0.84) / 1.68;
        int   col_i = clamp(int(floor(u01 * 6.0)), 0, 5);
        float in_c  = frac(u01 * 6.0);
        float y01   = (uv.y + 0.78) / 1.56;
        float bar_h = (col_i == 0) ? (0.24 + 0.72 * pc.throttle_rt)
                    : (col_i == 1) ? clamp(log2(max(pc.gamma, 1.0)) / 9.0 + 0.16, 0.16, 0.98)
                    : (col_i == 2) ? (0.36 + 0.56 * pc.beta)
                    : (col_i == 3) ? (0.58 + 0.14 * sin(pc.time_s * 3.1))
                    : (col_i == 4) ? (0.22 + 0.65 * abs(pc.rcs_yaw))
                                   : (0.86 - 0.25 * pc.brake_lt);
        float mask  = step(0.18, in_c) * step(in_c, 0.82) * step(0.18, frac(y01 * 10.0));
        float lit   = step(y01, bar_h);
        float3 bc   = (col_i == 1 && pc.gamma > 3.0) ? amb : cyan;
        col += bc * mask * (0.10 + 1.45 * lit);
    }

    return col * (0.90 + 0.10 * sin(uv.y * 80.0));
}

// Cook-Torrance GGX PBR Microfacet Shading with Live Relativistic Light & Glowing Console Bounce
float3 shadePbrCockpit(float3 p, float3 n, float3 v_dir, int mat, float ao) {
    if (mat == 3) return evalCenterMfd(p);
    if (mat == 4) return evalLeftMfd(p);
    if (mat == 5) return evalRightMfd(p);
    if (mat == 6) {
        float3 led = lerp(float3(0.20, 1.15, 1.55), float3(1.65, 0.68, 0.16), pc.brake_lt);
        return led * (1.15 + 0.50 * pc.throttle_rt);
    }

    float  dop_mix = clamp(pc.beta * 1.15, 0.0, 1.0);
    float3 ext_col = lerp(float3(0.90, 0.95, 1.08), float3(0.45, 0.85, 1.75), dop_mix)
                   * (0.85 + 0.70 * dop_mix + 0.30 * pc.throttle_rt);
    // Atmospheric re-entry fire, solar fuel scoop golden glow, and pulse-laser muzzle flash light the 3D cockpit!
    if (pc.reentry_heat > 0.02) {
        float flick = 0.80 + 0.25 * sin(pc.time_s * 38.0 + p.x * 12.0);
        ext_col += float3(2.4, 0.72, 0.14) * (pc.reentry_heat * flick * 1.6);
    }
    if (pc.fuel_scoop > 0.02) {
        ext_col += float3(1.8, 1.25, 0.42) * (pc.fuel_scoop * 0.95);
    }
    if (pc.laser_fire > 0.02) {
        ext_col += float3(0.35, 1.45, 2.2) * (pc.laser_fire * 1.15);
    }
    float3 ext_dir = normalize(float3(0.32, 0.55, -0.78));

    // Console emissive bounce light illuminating the sculpted deck, bezels & titanium ribs
    float3 con_pos = float3(clamp(p.x, -0.48, 0.48), -0.34, -0.98);
    float3 to_con  = con_pos - p;
    float  con_d2  = dot(to_con, to_con);
    float3 con_dir = to_con / max(sqrt(con_d2), 1e-4);
    float  con_att = 1.0 / (0.15 + 4.5 * con_d2);
    float3 con_col = lerp(float3(0.16, 0.78, 1.15), float3(1.25, 0.55, 0.14), pc.brake_lt) * 0.45;

    float3 base_albedo = float3(0.085, 0.098, 0.118);
    float  rough       = 0.28;
    float  metallic    = 0.86;

    if (mat == 2) {
        float weave = 0.5 + 0.5 * sin(p.x * 220.0) * sin(p.z * 220.0);
        float seam  = smoothstep(0.47, 0.495, abs(frac(p.x * 3.4) - 0.5));
        base_albedo = float3(0.10, 0.12, 0.125) * (0.90 + 0.14 * weave) * (1.0 - 0.45 * seam);
        rough       = 0.44;
        metallic    = 0.22;
    } else if (mat == 7) {
        base_albedo = float3(0.13, 0.145, 0.17);
        rough       = 0.32;
        metallic    = 0.78;
    } else {
        float groove = smoothstep(0.46, 0.495, abs(frac(p.y * 7.5) - 0.5));
        float brush  = hash31(floor(p * float3(140.0, 26.0, 140.0)));
        float paint = smoothstep(0.02,0.04,abs(p.y+0.15));
        base_albedo = lerp(float3(0.90,0.21,0.044),float3(0.53,0.56,0.51),paint) * (0.86 + 0.24 * brush) * (1.0 - 0.50 * groove);
        rough        = lerp(0.22, 0.34, brush);
        metallic     = 0.48;
    }

    float3 f0     = lerp(float3(0.04), base_albedo, metallic);
    float3 diff_a = base_albedo * (1.0 - metallic);
    float  a2     = rough * rough;
    float  ndotv  = max(dot(n, v_dir), 0.001);

    float3 col = float3(0.0);
    // Exterior relativistic starlight / Doppler headlight
    {
        float3 h     = normalize(ext_dir + v_dir);
        float  ndotl = max(dot(n, ext_dir), 0.0);
        float  ndoth = max(dot(n, h), 0.0);
        float  vdoth = max(dot(v_dir, h), 0.0);
        float  den   = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float  D     = a2 / max(3.14159 * den * den, 1e-4);
        float3 F     = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
        float  k     = (rough + 1.0) * (rough + 1.0) * 0.125;
        float  G     = (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k));
        col += (diff_a / 3.14159 + (D * F * G) / max(4.0 * ndotv * ndotl, 0.001)) * ext_col * ndotl;
    }
    // Emissive MFD console reflection & bounce onto metallic bridge deck
    {
        float3 h     = normalize(con_dir + v_dir);
        float  ndotl = max(dot(n, con_dir), 0.0);
        float  ndoth = max(dot(n, h), 0.0);
        float  den   = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float  D     = a2 / max(3.14159 * den * den, 1e-4);
        float3 F     = f0 + (1.0 - f0) * pow(1.0 - max(dot(v_dir, h), 0.0), 5.0);
        col += (diff_a * 0.40 + D * F * 0.25) * con_col * (ndotl * con_att);
    }

    float fres_rim = pow(1.0 - ndotv, 4.0);
    col += (base_albedo * 0.14 + f0 * fres_rim * 0.28) * ext_col;
    return max(col * ao, float3(0.0));
}

// Crystal-clear Canopy Glass (ZERO gray haze on black space!) + 3D Holographic Prograde & Warp Dust
float3 shadeCanopyGlassAndHolo(float3 rd, float3 ext_xyz, float exp_inv) {
    float3 holo_rgb = float3(0.0);

    // 1. 3D Holographic Prograde Velocity Vector (-O-) projected in ship-local space
    float3 v_dir = normalize(pc.vel_in_ship);
    float  v_cos = dot(rd, v_dir);
    if (v_cos > 0.96) {
        float3 v_r = normalize(cross(v_dir, float3(0.0, 1.0, 0.0001)));
        float3 v_u = normalize(cross(v_r, v_dir));
        float2 d2  = float2(dot(rd, v_r), dot(rd, v_u));
        float  ang = length(d2);
        float  ring = exp(-abs(ang - 0.0145) * 360.0);
        float  wing = exp(-abs(d2.y) * 460.0) * step(0.015, abs(d2.x)) * step(abs(d2.x), 0.032);
        float  fin  = exp(-abs(d2.x) * 460.0) * step(0.015, d2.y) * step(d2.y, 0.028);
        float  dotc = exp(-ang * 420.0) * 0.35;
        float3 pcol = ((pc.flags & 4u) != 0u) ? float3(1.50, 0.82, 0.20) : float3(0.20, 1.15, 1.45);
        holo_rgb += pcol * (ring + wing + fin + dotc) * (0.45 + 0.55 * smoothstep(0.0, 0.08, pc.beta));
    }

    // 2. Subtle 3D Roll-Stabilized Attitude Brackets locked to ship nose (-Z)
    float nose_cos = -rd.z;
    if (nose_cos > 0.85) {
        float2 n2 = float2(rd.x, rd.y) / max(nose_cos, 0.1);
        float2 nr = mul(rot2(-pc.ship_roll), n2);
        float brk_h = exp(-abs(nr.y) * 320.0) * step(0.185, abs(nr.x)) * step(abs(nr.x), 0.240);
        float brk_v = exp(-abs(abs(nr.x) - 0.185) * 320.0) * step(abs(nr.y), 0.020);
        holo_rgb += float3(0.18, 0.90, 1.15) * (brk_h + brk_v) * 0.26;
    }

    // 3. Subtle 3D Relativistic Warp Dust Streaks when moving through space
    if ((pc.flags & 2u) != 0u && (pc.beta > 0.008 || pc.throttle_rt > 0.05)) {
        float spd = clamp(pc.beta * 1.4 + pc.throttle_rt * 0.35, 0.0, 1.6);
        float3 v_r = normalize(cross(v_dir, float3(0.0, 1.0, 0.0001)));
        float3 v_u = normalize(cross(v_r, v_dir));
        float  ca  = dot(rd, v_dir);
        float  sa  = length(float2(dot(rd, v_r), dot(rd, v_u)));
        if (sa > 0.06 && abs(ca) < 0.992) {
            float phi    = atan2(dot(rd, v_u), dot(rd, v_r));
            float z_par  = ca / max(sa, 0.08);
            float cell_p = floor(phi * 16.0);
            float cell_z = floor(z_par * 2.2 + pc.time_s * (1.8 + 7.5 * spd));
            float h_mote = hash21(float2(cell_p, cell_z));
            if (h_mote > 0.945) {
                float fp = frac(phi * 16.0) - 0.5;
                float fz = frac(z_par * 2.2 + pc.time_s * (1.8 + 7.5 * spd)) - 0.5;
                float streak = exp(-(fp * fp * 220.0 + fz * fz * (20.0 / (0.35 + spd * 1.8))));
                float3 scol  = lerp(float3(0.85, 0.92, 1.0), float3(0.45, 0.85, 1.45), clamp(ca * 0.5 + 0.5, 0.0, 1.0));
                holo_rgb += scol * streak * (0.24 * spd * smoothstep(0.06, 0.25, sa));
            }
        }
    }

    // 4. Atmospheric Re-Entry Thermal Plasma Licking the Curved Canopy Edges!
    if (pc.reentry_heat > 0.02) {
        float edge = clamp(length(rd.xy * float2(1.05, 1.35)) - 0.28, 0.0, 1.0);
        float ang  = atan2(rd.y, rd.x);
        float streak = 0.55 + 0.45 * sin(ang * 14.0 + pc.time_s * 18.0) * cos(ang * 9.0 - pc.time_s * 11.0);
        float p_glow = pow(edge, 1.8) * streak * pc.reentry_heat;
        float3 fire_c = lerp(float3(1.85, 0.42, 0.06), float3(2.8, 1.55, 0.45), p_glow);
        holo_rgb += fire_c * (p_glow * 1.35);
    }

    // 5. Twin 3D HDR Pulse Laser Beams Converging Ahead from Left & Right Wing Hardpoints!
    if (pc.laser_fire > 0.02 && rd.z < -0.2) {
        float2 p2 = rd.xy / max(-rd.z, 0.15);
        for (float side = -1.0; side <= 1.0; side += 2.0) {
            float2 a = float2(side * 0.52, -0.34); // Wing hardpoint screen origin
            float2 b = float2(0.0, 0.0);           // Convergence reticle ahead
            float2 ab = b - a;
            float  t_seg = clamp(dot(p2 - a, ab) / max(dot(ab, ab), 1e-5), 0.0, 1.0);
            float  dist  = length((p2 - a) - ab * t_seg);
            // Animated plasma bolt pulses racing from wings toward target
            float  pulse = smoothstep(0.15, 0.85, sin(t_seg * 18.0 - pc.time_s * 55.0) * 0.5 + 0.5);
            float  core  = exp(-dist * 145.0) * (0.45 + 0.85 * pulse);
            float  halo  = exp(-dist * 36.0)  * 0.35;
            float3 lcol  = lerp(float3(0.25, 1.35, 2.6), float3(1.5, 2.2, 2.8), core);
            holo_rgb += lcol * (core + halo) * (pc.laser_fire * (0.35 + 0.65 * t_seg));
        }
    }

    // 6. Expanding Holographic Discovery Scanner Wave Ring!
    if (pc.scan_wave > 0.01 && pc.scan_wave < 0.99 && rd.z < -0.1) {
        float2 p2 = rd.xy / max(-rd.z, 0.15);
        float  r_ang = length(p2);
        float  r_tgt = pc.scan_wave * 1.15;
        float  ring  = exp(-abs(r_ang - r_tgt) * 42.0) * (1.0 - pc.scan_wave);
        float  grid  = 0.7 + 0.3 * sin(atan2(p2.y, p2.x) * 24.0);
        holo_rgb += float3(0.18, 1.45, 1.85) * (ring * grid * 1.25);
    }

    if (any(holo_rgb > float3(1e-5))) {
        return ext_xyz + rec709ToXyz(holo_rgb) * exp_inv;
    }
    return ext_xyz;
}

// Wave32 3D PBR Ray-Marched Starship Bridge Cockpit Pass (8x4 swizzled tile, 32x1x1 satisfies VUID-02757)
[shader("compute")]
[numthreads(32, 1, 1)]
void cockpit3dMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 4u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height || (pc.flags & 1u) == 0u) {
        return;
    }

    float nx = ((float(px.x) + 0.5) / float(pc.width)) * 2.0 - 1.0;
    float ny = 1.0 - ((float(px.y) + 0.5) / float(pc.height)) * 2.0;
    float3 rd = normalize(pc.head_fwd
                        + (nx * pc.tan_half_fov_x) * pc.head_right
                        + (ny * pc.tan_half_fov_y) * pc.head_up);
    float3 ro = pc.head_eye_pos;

    // Auto-exposure inverse keeps cockpit & holographic MFDs crisp at all speeds (beta=0 .. gamma=7071)
    float cur_exp = exposure_buf[0].exposure_scale;
    if (!isfinite(cur_exp) || cur_exp <= 1e-10) {
        cur_exp = 1.0;
    }
    float exp_inv = (1.0 / clamp(cur_exp, 1e-8, 2.5)) * 0.65;

    // Fast sphere-traced ray march through 3D cockpit interior
    float t   = 0.05;
    int   mat = 0;
    bool  hit = false;

    for (int step = 0; step < 44; ++step) {
        float3 p = ro + rd * t;
        MapHit m = mapCockpit(p);
        if (m.d < 0.0018) {
            mat = m.mat;
            hit = true;
            break;
        }
        t += m.d;
        if (t > 2.15) {
            break;
        }
    }

    float4 prev = io_linear_xyz[px];
    if (hit) {
        float3 p_hit = ro + rd * t;
        float3 n_hit = calcNormal(p_hit);
        float  ao    = calcAO(p_hit, n_hit);
        float3 c_rgb = shadePbrCockpit(p_hit, n_hit, -rd, mat, ao);
        float3 c_xyz = rec709ToXyz(c_rgb) * exp_inv;
        if (all(isfinite(c_xyz))) {
            io_linear_xyz[px] = float4(max(c_xyz, float3(0.0)), prev.a);
        }
    } else {
        float3 out_xyz = shadeCanopyGlassAndHolo(rd, prev.rgb, exp_inv);
        if (all(isfinite(out_xyz))) {
            io_linear_xyz[px] = float4(max(out_xyz, float3(0.0)), prev.a);
        }
    }
}
