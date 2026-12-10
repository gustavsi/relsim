struct ExposureState {
    float exposure_scale;
    float avg_ev;
    float low_ev;
    float high_ev;
    uint  nonblack_pixels;
    uint  total_pixels;
    uint  pad0;
    uint  pad1;
};

struct EvReducePC {
    float ev_min;             // -24.0
    float ev_range;           //  64.0
    float low_percentile;     //  0.20 (20% trim)
    float high_percentile;    //  0.95 (95% trim)
    float adapt_alpha;        //  1.0 for instant (--verify), dt-based for interactive
    float manual_exposure;    //  > 0 overrides auto-exposure immediately
    float key_value;          //  0.18 middle gray
    uint  total_pixels;
    float max_exposure_scale; //  > 0 caps dark-adapted sensitivity ceiling (human eye pupil limit)
};

[[vk::binding(0, 0)]] StructuredBuffer<uint>            global_hist;
[[vk::binding(1, 0)]] RWStructuredBuffer<ExposureState> exposure_out;

[[vk::push_constant]] EvReducePC pc;

groupshared uint s_bins[256]; // 1 KB LDS

// Wave64 single-workgroup [20%, 95%] percentile-trimmed 64-stop EV reduction
[shader("compute")]
[numthreads(256, 1, 1)]
void evReduceMain(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    s_bins[lid] = global_hist[lid];
    GroupMemoryBarrierWithGroupSync();

    if (lid != 0u) {
        return;
    }

    // Sum non-black bins 1..255 (bin 0 is deep-space void <= 2^-24)
    uint nonblack = 0u;
    for (uint i = 1u; i < 256u; ++i) {
        nonblack += s_bins[i];
    }

    float avg_ev  = 0.0;
    float low_ev  = pc.ev_min;
    float high_ev = pc.ev_min + pc.ev_range;

    if (nonblack > 0u) {
        float low_cut  = float(nonblack) * pc.low_percentile;
        float high_cut = float(nonblack) * pc.high_percentile;
        float running  = 0.0;
        float w_sum    = 0.0;
        float ev_sum   = 0.0;
        bool  found_lo = false;

        for (uint i = 1u; i < 256u; ++i) {
            float c = float(s_bins[i]);
            if (c <= 0.0) continue;

            float r0 = running;
            float r1 = running + c;
            running = r1;

            // Overlap of [r0, r1] with [low_cut, high_cut]
            float lo = max(r0, low_cut);
            float hi = min(r1, high_cut);
            float take = max(hi - lo, 0.0);

            float bin_ev = pc.ev_min + ((float(i) - 0.5) / 254.0) * pc.ev_range;
            if (!found_lo && r1 >= low_cut) {
                low_ev   = bin_ev;
                found_lo = true;
            }
            if (r0 <= high_cut) {
                high_ev = bin_ev;
            }
            if (take > 0.0) {
                ev_sum += bin_ev * take;
                w_sum  += take;
            }
        }
        if (w_sum > 0.0) {
            avg_ev = ev_sum / w_sum;
        }
    }

    float target_exp = pc.key_value / max(exp2(avg_ev), 1e-12);
    float max_exp    = (pc.max_exposure_scale > 0.0) ? pc.max_exposure_scale : 1e10;
    target_exp = clamp(target_exp, 1e-14, max_exp);

    float final_exp = target_exp;
    if (pc.manual_exposure > 0.0) {
        final_exp = pc.manual_exposure;
    } else if (pc.adapt_alpha < 0.999) {
        float prev = exposure_out[0].exposure_scale;
        if (isfinite(prev) && prev > 0.0) {
            final_exp = lerp(prev, target_exp, clamp(pc.adapt_alpha, 0.0, 1.0));
        }
    }

    exposure_out[0].exposure_scale  = isfinite(final_exp) ? final_exp : 1.0;
    exposure_out[0].avg_ev          = avg_ev;
    exposure_out[0].low_ev          = low_ev;
    exposure_out[0].high_ev         = high_ev;
    exposure_out[0].nonblack_pixels = nonblack;
    exposure_out[0].total_pixels    = pc.total_pixels;
    exposure_out[0].pad0            = 0u;
    exposure_out[0].pad1            = 0u;
}
