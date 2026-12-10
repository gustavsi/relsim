module bloom_common;

public static const uint  kFftW  = 1024u;
public static const uint  kFftH  = 512u;
public static const uint  kLog2W = 10u;
public static const uint  kLog2H = 9u;
public static const float kTwoPi = 6.28318530717958647692;

public struct ExposureState {
    public float exposure_scale;
    public float avg_ev;
    public float low_ev;
    public float high_ev;
    public uint  nonblack_pixels;
    public uint  total_pixels;
    public uint  pad0;
    public uint  pad1;
};

public struct BloomFftPC {
    public uint  src_width;
    public uint  src_height;
    public uint  active_width;      // <= 896 (>= 12.5% guard band in 1024)
    public uint  active_height;     // <= 448 (>= 12.5% guard band in 512)
    public float override_exposure; // > 0 overrides SSBO exposure
    public uint  mode;              // 0 = normal bloom, 1 = PSF OTF build, 2 = unit impulse test
    public uint  pad0;
    public uint  pad1;
};

public float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
