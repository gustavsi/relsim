module boost_fp64;

import common.types;

public struct BoostResult {
    public float3 d_rest;
    public float  doppler;
};

public struct BoostResultFP64 {
    public double3 d_rest;
    public double  doppler;
};

// 26-FLOP pre-projected FP64 relativistic boost core (SGPR-fed via <= 256 B push constants).
// Eliminates 1 - beta and 1 - cos(theta) catastrophic cancellation up to gamma = 1e6.
public BoostResult boostRayTargetedFP64(double2 ndc, in CameraBoostPC pc) {
    double px = fma(ndc.x, pc.r_para, fma(ndc.y, pc.u_para, pc.f_para));
    double py = fma(ndc.x, pc.r_p1,   fma(ndc.y, pc.u_p1,   pc.f_p1));
    double pz = fma(ndc.x, pc.r_p2,   fma(ndc.y, pc.u_p2,   pc.f_p2));

    double perp2 = fma(py, py, pz * pz);
    double len2  = fma(px, px, perp2);
    double invL  = rsqrt(len2);
    double L     = len2 * invL;

    double one_m_ct = (px >= 0.0) ? (perp2 / (L * (L + px))) : (1.0 - px * invL);
    double denom    = fma(pc.beta, one_m_ct, pc.one_minus_beta);

    // Immediate downcast to FP32 before BVH8 traversal, texture sampling, and shading
    float inv_g_denom = float(1.0 / (pc.gamma * denom));
    float rest_para   = float((pc.one_minus_beta - one_m_ct) / denom);
    float perp_scale  = float(invL) * inv_g_denom;

    BoostResult res;
    res.doppler = inv_g_denom;
    res.d_rest  = normalize(rest_para * pc.v_hat_f32
                  + (float(py) * perp_scale) * pc.e1_f32
                  + (float(pz) * perp_scale) * pc.e2_f32);
    return res;
}

// Full-precision FP64 boost used ONLY by the 1-pixel center reticle probe
public BoostResultFP64 boostRayExactFP64(double2 ndc, in CameraBoostPC pc) {
    double px = fma(ndc.x, pc.r_para, fma(ndc.y, pc.u_para, pc.f_para));
    double py = fma(ndc.x, pc.r_p1,   fma(ndc.y, pc.u_p1,   pc.f_p1));
    double pz = fma(ndc.x, pc.r_p2,   fma(ndc.y, pc.u_p2,   pc.f_p2));

    double perp2 = fma(py, py, pz * pz);
    double len2  = fma(px, px, perp2);
    double invL  = rsqrt(len2);
    double L     = len2 * invL;

    double one_m_ct = (px >= 0.0) ? (perp2 / (L * (L + px))) : (1.0 - px * invL);
    double denom    = fma(pc.beta, one_m_ct, pc.one_minus_beta);

    double inv_g_denom = 1.0 / (pc.gamma * denom);
    double rest_para   = (pc.one_minus_beta - one_m_ct) / denom;
    double perp_scale  = invL * inv_g_denom;

    double3 vh = double3(pc.v_hat_f32);
    double3 e1 = double3(pc.e1_f32);
    double3 e2 = double3(pc.e2_f32);

    BoostResultFP64 res;
    res.doppler = inv_g_denom;
    res.d_rest  = normalize(rest_para * vh + (py * perp_scale) * e1 + (pz * perp_scale) * e2);
    return res;
}

// Cancellation-free FP32 path for low-gamma wide-FOV regimes (0.000 ms FP64 cost)
public BoostResult boostRayCF_FP32(float2 ndc, in CameraBoostPC pc) {
    float px = fma(ndc.x, float(pc.r_para), fma(ndc.y, float(pc.u_para), float(pc.f_para)));
    float py = fma(ndc.x, float(pc.r_p1),   fma(ndc.y, float(pc.u_p1),   float(pc.f_p1)));
    float pz = fma(ndc.x, float(pc.r_p2),   fma(ndc.y, float(pc.u_p2),   float(pc.f_p2)));

    float perp2 = fma(py, py, pz * pz);
    float len2  = fma(px, px, perp2);
    float invL  = rsqrt(len2);
    float L     = len2 * invL;

    // Kraus-Zahn toggle: allow disabling geometric aberration while keeping Doppler
    if ((pc.flags & kRelFlagAberration) == 0u) {
        BoostResult no_ab;
        no_ab.d_rest  = normalize((px * invL) * pc.v_hat_f32 + (py * invL) * pc.e1_f32 + (pz * invL) * pc.e2_f32);
        float omc     = (px >= 0.0) ? (perp2 / (L * (L + px))) : (1.0 - px * invL);
        float den     = fma(float(pc.beta), omc, float(pc.one_minus_beta));
        no_ab.doppler = 1.0 / (float(pc.gamma) * den);
        return no_ab;
    }

    float beta_f = float(pc.beta);
    float omb_f  = float(pc.one_minus_beta);
    float gam_f  = float(pc.gamma);

    float one_m_ct = (px >= 0.0) ? (perp2 / (L * (L + px))) : (1.0 - px * invL);
    float denom    = fma(beta_f, one_m_ct, omb_f);

    float inv_g_denom = 1.0 / (gam_f * denom);
    float rest_para   = (omb_f - one_m_ct) / denom;
    float perp_scale  = invL * inv_g_denom;

    BoostResult res;
    res.doppler = inv_g_denom;
    res.d_rest  = normalize(rest_para * pc.v_hat_f32
                  + (py * perp_scale) * pc.e1_f32
                  + (pz * perp_scale) * pc.e2_f32);
    return res;
}

// Dual-level gated entry point supporting arbitrary sub-pixel coordinates (for 4x4 SSAA)
public BoostResult boostCameraRaySubpixel(double2 pixel_pos, in CameraBoostPC pc) {
    double2 ndc_d = double2(
        (pixel_pos.x / double(pc.width)) * 2.0 - 1.0,
        1.0 - (pixel_pos.y / double(pc.height)) * 2.0
    );

    if (pc.enable_fp64_gate == 0u) {
        return boostRayCF_FP32(float2(ndc_d), pc);
    }
    if (pc.enable_fp64_gate == 2u) {
        return boostRayTargetedFP64(ndc_d, pc);
    }

    // Wave-uniform check: only waves touching the compressed forward cone enter FP64
    float2 ndc_f = float2(ndc_d);
    float px = fma(ndc_f.x, float(pc.r_para), fma(ndc_f.y, float(pc.u_para), float(pc.f_para)));
    float py = fma(ndc_f.x, float(pc.r_p1),   fma(ndc_f.y, float(pc.u_p1),   float(pc.f_p1)));
    float pz = fma(ndc_f.x, float(pc.r_p2),   fma(ndc_f.y, float(pc.u_p2),   float(pc.f_p2)));
    float cos_t_approx = px * rsqrt(px * px + py * py + pz * pz);

    if (WaveActiveAnyTrue(cos_t_approx > 0.995)) {
        return boostRayTargetedFP64(ndc_d, pc);
    }
    return boostRayCF_FP32(ndc_f, pc);
}

public BoostResult boostCameraRay(uint2 pixel, in CameraBoostPC pc) {
    return boostCameraRaySubpixel(double2(double(pixel.x) + 0.5, double(pixel.y) + 0.5), pc);
}

// Lorentz transformation of a past light-cone null ray from S_world to moving object frame S_obj
public struct ObjectFrameRay {
    public float3 o_obj;
    public float  t_obs_obj;
    public float3 d_obj;
    public float  kappa_obj;
};

public ObjectFrameRay transformRayToObjectFrame(float3 x_obs,
                                                float t_obs,
                                                float3 d_world,
                                                float3 x_obj0,
                                                float3 v_obj_hat,
                                                float beta_obj,
                                                float gamma_obj) {
    float3 dx0      = x_obs - x_obj0;
    float  dx0_para = dot(dx0, v_obj_hat);
    float3 dx0_perp = dx0 - dx0_para * v_obj_hat;

    float  dw_para = dot(d_world, v_obj_hat);
    float3 dw_perp = d_world - dw_para * v_obj_hat;

    ObjectFrameRay out;
    out.o_obj     = dx0_perp + gamma_obj * (dx0_para - beta_obj * t_obs) * v_obj_hat;
    out.t_obs_obj = gamma_obj * (t_obs - beta_obj * dx0_para);
    out.kappa_obj = max(gamma_obj * (1.0 + beta_obj * dw_para), 1e-12);
    out.d_obj     = normalize((dw_perp + gamma_obj * (dw_para + beta_obj) * v_obj_hat) / out.kappa_obj);
    return out;
}
