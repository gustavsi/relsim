module ray_cones;

static const float kPi = 3.14159265358979323846;

public struct TextureGrads {
    public float2 uv;
    public float2 ddx;
    public float2 ddy;
};

// Build orthonormal tangent frame perpendicular to a unit ray direction
void buildRayOrthonormal(float3 d, out float3 t1, out float3 t2) {
    float3 ref = (abs(d.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t1 = normalize(cross(ref, d));
    t2 = cross(d, t1);
}

// Project isotropic ray-cone disk of radius r_cone onto surface plane with normal n
void projectConeEllipse(float3 d, float3 n, float r_cone, out float3 dp1, out float3 dp2) {
    float3 t1, t2;
    buildRayOrthonormal(d, t1, t2);
    float nd = dot(n, d);
    float denom = (abs(nd) > 1e-3) ? nd : ((nd >= 0.0) ? 1e-3 : -1e-3);
    // Anisotropic tangent-plane ellipse axes (Akenine-Moller et al. 2021)
    dp1 = (t1 - (dot(n, t1) / denom) * d) * r_cone;
    dp2 = (t2 - (dot(n, t2) / denom) * d) * r_cone;
}

// Relativistic Doppler-scaled equirectangular sphere UV + analytical Jacobian gradients for SampleGrad.
// Aberration expands solid angle by D^2, so linear angular spread scales by D_total.
public TextureGrads computeSphereEquirectGrads(float3 n_hit,
                                               float3 d_ray,
                                               float t_hit,
                                               float radius,
                                               float doppler_total,
                                               float pixel_angle_rad) {
    TextureGrads out;
    out.uv = float2(
        atan2(n_hit.z, n_hit.x) / (2.0 * kPi) + 0.5,
        acos(clamp(n_hit.y, -1.0, 1.0)) / kPi
    );

    // Doppler-scaled ray cone width at hit distance
    float alpha_eff = pixel_angle_rad * max(doppler_total, 1e-4);
    float r_cone    = min(t_hit * alpha_eff, radius * 0.5);

    float3 dp1, dp2;
    projectConeEllipse(d_ray, n_hit, r_cone, dp1, dp2);

    float inv_2piR = 1.0 / (2.0 * kPi * max(radius, 1e-6));
    float inv_piR  = 1.0 / (kPi * max(radius, 1e-6));
    float horiz2   = max(n_hit.x * n_hit.x + n_hit.z * n_hit.z, 1e-6);
    float sin_th   = max(sqrt(max(1.0 - n_hit.y * n_hit.y, 0.0)), 1e-6);

    out.ddx = float2(
        (n_hit.x * dp1.z - n_hit.z * dp1.x) * inv_2piR / horiz2,
        -dp1.y * inv_piR / sin_th
    );
    out.ddy = float2(
        (n_hit.x * dp2.z - n_hit.z * dp2.x) * inv_2piR / horiz2,
        -dp2.y * inv_piR / sin_th
    );
    return out;
}

// Relativistic ray-cone gradients for planar/triangulated BVH8 surfaces
public TextureGrads computePlanarSurfaceGrads(float3 p_local,
                                              float3 n_local,
                                              float3 d_ray,
                                              float t_hit,
                                              float doppler_total,
                                              float pixel_angle_rad) {
    // Choose dominant planar UV axes from face normal
    float3 an = abs(n_local);
    float3 u_axis, v_axis;
    if (an.x >= an.y && an.x >= an.z) {
        u_axis = float3(0.0, 0.0, 1.0);
        v_axis = float3(0.0, 1.0, 0.0);
    } else if (an.y >= an.x && an.y >= an.z) {
        u_axis = float3(1.0, 0.0, 0.0);
        v_axis = float3(0.0, 0.0, 1.0);
    } else {
        u_axis = float3(1.0, 0.0, 0.0);
        v_axis = float3(0.0, 1.0, 0.0);
    }

    TextureGrads out;
    out.uv = float2(dot(p_local, u_axis) + 0.5, dot(p_local, v_axis) + 0.5);

    float r_cone = t_hit * pixel_angle_rad * max(doppler_total, 1e-4);
    float3 dp1, dp2;
    projectConeEllipse(d_ray, n_local, r_cone, dp1, dp2);

    out.ddx = float2(dot(dp1, u_axis), dot(dp1, v_axis));
    out.ddy = float2(dot(dp2, u_axis), dot(dp2, v_axis));
    return out;
}

// Equal-area octahedral encoding and ray-cone gradient helper for all-sky CMB/dust maps
public float2 octahedralEncode(float3 d) {
    float3 p = d / (abs(d.x) + abs(d.y) + abs(d.z) + 1e-12);
    if (p.z < 0.0) {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p.xy = (1.0 - abs(p.yx)) * s;
    }
    return p.xy * 0.5 + 0.5;
}

public TextureGrads computeOctahedralSkyGrads(float3 d_rest, float doppler, float pixel_angle_rad) {
    TextureGrads out;
    out.uv = octahedralEncode(d_rest);
    float3 t1, t2;
    buildRayOrthonormal(d_rest, t1, t2);
    float ang = min(pixel_angle_rad * max(doppler, 1e-4), 0.25);
    float2 uv1 = octahedralEncode(normalize(d_rest + t1 * ang));
    float2 uv2 = octahedralEncode(normalize(d_rest + t2 * ang));
    // Guard against octahedral fold discontinuity
    float2 d1 = uv1 - out.uv;
    float2 d2 = uv2 - out.uv;
    out.ddx = (dot(d1, d1) < 0.04) ? d1 : float2(ang * 0.25, 0.0);
    out.ddy = (dot(d2, d2) < 0.04) ? d2 : float2(0.0, ang * 0.25);
    return out;
}
