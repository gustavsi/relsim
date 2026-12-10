import common.types;
import render.scene_trace;

[[vk::binding(0, 0)]] RaytracingAccelerationStructure tlas_array[9];
[[vk::binding(1, 0)]] RWTexture2D<float4> out_linear_xyz;
[[vk::binding(2, 0)]] RWTexture2D<float4> out_diag;
[[vk::binding(3, 0)]] Sampler2D<float4>   blackbody_lut;
[[vk::binding(4, 0)]] Sampler2D<float4>   surface_tex;
[[vk::binding(5, 0)]] RWTexture2D<float2> out_ssaa_aux;
[[vk::binding(6, 0)]] Texture2D<float4>   materials_16band;
[[vk::binding(7, 0)]] Sampler2D<float4>   atmo_lut[4];
[[vk::binding(8, 0)]] Sampler2D<float>    cmb_oct_map;
[[vk::binding(9, 0)]] Sampler2D<float4>   dust_oct_map;

[[vk::push_constant]] CameraBoostPC pc;

[shader("compute")]
[numthreads(32, 1, 1)]
void primaryRayMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint2 px = uint2(gid.x * 8u + (gtid.x & 7u),
                     gid.y * 4u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height) {
        return;
    }

    bool is_probe = (px.x == (pc.width >> 1u)) && (px.y == (pc.height >> 1u));
    double2 p_pos = double2(double(px.x) + 0.5, double(px.y) + 0.5);

    TraceSampleResult res = traceRelativisticSample(
        p_pos, is_probe, true, pc, tlas_array, blackbody_lut, surface_tex,
        materials_16band, atmo_lut, cmb_oct_map, dust_oct_map);

    out_linear_xyz[px] = float4(res.rad_xyz, 1.0);
    out_diag[px]       = float4(res.t_best, res.doppler_total, res.hit_id, res.finite_ok ? 1.0 : 0.0);
    out_ssaa_aux[px]   = float2(min(res.doppler_total, 65000.0), res.edge_metric);
}
