module types;

public static const uint kRelFlagAberration      = 1u << 0;
public static const uint kRelFlagDopplerShift    = 1u << 1;
public static const uint kRelFlagBeamingD4       = 1u << 2;
public static const uint kRelFlagFiniteLightTime = 1u << 3;
public static const uint kRelFlagSurfaceGridTex  = 1u << 4;
public static const uint kRelFlagRichVisuals     = 1u << 5;

// Layout-identical to relsim::physics::AnalyticSphere (112 bytes)
public struct AnalyticSphere {
    public float3 center;
    public float  radius;
    public float3 albedo_xyz;
    public float  emissive_scale;
    public float3 vel_beta;
    public float  gamma;
    public float  temp_k;
    public uint   material_id;
    public float  rest_bol_flux;
    public float  atmosphere_km;
    public double center_d_x;
    public double center_d_y;
    public double center_d_z;
    public double radius_d;
    public float3 light_dir;
    public uint surface_seed;
};

// Layout-identical to relsim::physics::MovingTlasGroup (64 bytes)
public struct MovingTlasGroup {
    public float3 x_obj0;
    public float  beta_obj;
    public float3 v_obj_hat;
    public float  gamma_obj;
    public float3 bound_center;
    public float  bound_radius;
    public uint   tlas_slot;
    public uint   custom_id_base;
    public float  one_minus_beta;
    public uint   pad0;
};

// Layout-identical to relsim::physics::GpuProbeResult (64 bytes, strict std430 aligned)
public struct GpuProbeResult {
    public double t_ret_scene;
    public double tau_emit_scene;
    public double lambda_world;
    public double doppler_total;
    public double bolometric_flux;
    public float  linear_x;
    public float  linear_y;
    public float  linear_z;
    public float  hit_id;
    public uint   valid;
    public uint   pad0;
};

// Layout-identical to relsim::physics::PointStar (48 bytes)
public struct PointStar {
    public float3 world_pos;
    public float  distance_pc;
    public float  lum_solar;
    public float  teff_k;
    public float  radius_rsun;
    public float  angular_radius_rad;
    public float3 flux_xyz;
    public uint   flags;
};

// Layout-identical to relsim::render::MeshGeomEntry (16 bytes)
public struct MeshGeomEntry {
    public uint64_t vert_bda;
    public uint64_t idx_bda;
};

// Layout-identical to relsim::physics::CameraBoostPC (256 bytes <= 256 B Vulkan 1.4 limit)
public struct CameraBoostPC {
    public double f_para;
    public double r_para;
    public double u_para;
    public double f_p1;
    public double r_p1;
    public double u_p1;
    public double f_p2;
    public double r_p2;
    public double u_p2;

    public double beta;
    public double gamma;
    public double one_minus_beta;

    public float3 v_hat_f32;
    public uint   flags;

    public float3 e1_f32;
    public uint   width;

    public float3 e2_f32;
    public uint   height;

    public float3 cam_origin;
    public uint   sphere_count;

    public float  tan_half_fov_x;
    public float  tan_half_fov_y;
    public uint   star_count;
    public uint   has_tlas;

    public float  cmb_temp_k;
    public float  exposure_scale;
    public uint   enable_fp64_gate;
    public uint   scene_mode;

    public AnalyticSphere*  spheres;
    public PointStar*       stars;

    public MovingTlasGroup* moving_groups;
    public GpuProbeResult*  probe;
    public double           t_obs_scene;
    public uint             moving_group_count;
    public float            visual_time_s;
    public uint             atmosphere_index;
    public float            space_visibility;
    public uint64_t         mesh_table_bda;
};
