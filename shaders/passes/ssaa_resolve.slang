import common.types;
import render.scene_trace;

[[vk::binding(0, 0)]] RaytracingAccelerationStructure tlas_array[9];
[[vk::binding(1, 0)]] RWTexture2D<float4>    out_linear_xyz;
[[vk::binding(2, 0)]] StructuredBuffer<uint> tile_worklist;
[[vk::binding(3, 0)]] Sampler2D<float4>      blackbody_lut;
[[vk::binding(4, 0)]] Sampler2D<float4>      surface_tex;
[[vk::binding(5, 0)]] Texture2D<float4>      materials_16band;
[[vk::binding(6, 0)]] Sampler2D<float4>      atmo_lut[4];
[[vk::binding(7, 0)]] Sampler2D<float>       cmb_oct_map;
[[vk::binding(8, 0)]] Sampler2D<float4>      dust_oct_map;

[[vk::push_constant]] CameraBoostPC pc;

float mitchell1D(float x) {
    x = abs(x);
    if (x >= 2.0) return 0.0;
    const float B = 1.0 / 3.0;
    const float C = 1.0 / 3.0;
    float x2 = x * x;
    float x3 = x2 * x;
    if (x < 1.0) {
        return ((12.0 - 9.0 * B - 6.0 * C) * x3
              + (-18.0 + 12.0 * B + 6.0 * C) * x2
              + (6.0 - 2.0 * B)) / 6.0;
    }
    return ((-B - 6.0 * C) * x3
          + (6.0 * B + 30.0 * C) * x2
          + (-12.0 * B - 48.0 * C) * x
          + (8.0 * B + 24.0 * C)) / 6.0;
}

float halton2(uint idx) {
    uint bits = reversebits(idx);
    return float(bits) * 2.3283064365386963e-10;
}

float halton3(uint idx) {
    float f = 1.0;
    float r = 0.0;
    uint  i = idx;
    while (i > 0u) {
        f /= 3.0;
        r += f * float(i % 3u);
        i /= 3u;
    }
    return r;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ssaaResolveMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint packed = tile_worklist[gid.x];
    uint tx = packed & 0xFFFFu;
    uint ty = packed >> 16u;

    uint2 px = uint2(tx * 8u + (gtid.x & 7u),
                     ty * 8u + gid.y * 4u + (gtid.x >> 3u));
    if (px.x >= pc.width || px.y >= pc.height) {
        return;
    }

    float3 sum_xyz = float3(0.0);
    float  sum_w   = 0.0;

    for (uint s = 0u; s < 16u; ++s) {
        uint  sx  = s & 3u;
        uint  sy  = s >> 2u;
        float jx  = (float(sx) + halton2(s + 1u)) * 0.5 - 1.0;
        float jy  = (float(sy) + halton3(s + 1u)) * 0.5 - 1.0;

        float w = mitchell1D(jx) * mitchell1D(jy);
        TraceSampleResult res = traceRelativisticSample(
            double2(double(px.x) + 0.5 + double(jx), double(px.y) + 0.5 + double(jy)),
            false, false, pc, tlas_array, blackbody_lut, surface_tex,
            materials_16band, atmo_lut, cmb_oct_map, dust_oct_map);

        sum_xyz += res.rad_xyz * w;
        sum_w   += w;
    }

    float3 resolved = (abs(sum_w) > 1e-6) ? (sum_xyz / sum_w) : float3(0.0);
    bool finite_ok  = all(isfinite(resolved));
    out_linear_xyz[px] = float4(finite_ok ? max(resolved, float3(0.0)) : float3(0.0), 1.0);
}
