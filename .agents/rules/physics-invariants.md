# Physics & Colorimetry Invariants

1. **Coordinate System & Units:**
   - Right-handed Cartesian coordinates: `+X` right, `+Y` up, `-Z` forward at camera identity.
   - Maintain world/camera trajectories in **FP64** on the CPU with a **camera-centered floating origin** for 1–100 AU scales before uploading relative FP32 transforms to TLAS instances.

2. **Cancellation-Free Relativistic Kinematics (up to $\gamma = 10^6$):**
   - Parameterize inertial boosts by rapidity $\eta = \operatorname{atanh}(\beta)$, $\gamma = \cosh(\eta)$, $\beta = \tanh(\eta)$.
   - Always compute $1 - \beta = \frac{e^{-\eta}}{\cosh(\eta)}$ in FP64 — never `1.0 - beta`.
   - Avoid $1 - \cos\theta$ cancellation in the forward cone via:
     $$1 - \cos\theta = \begin{cases} \frac{p_\perp^2}{L(L + p_\parallel)}, & p_\parallel \ge 0 \\ 1 - \frac{p_\parallel}{L}, & p_\parallel < 0 \end{cases}$$
   - Relativistic radiance invariance: $I_{\text{obs}} = D^4 I_{\text{rest}}$ (bolometric) and $L_{\lambda,\text{obs}}(\lambda_{\text{obs}}) = D^5 L_{\lambda,\text{rest}}(D \lambda_{\text{obs}})$, so a blackbody of temperature $T$ appears as a blackbody of apparent temperature $T_{\text{app}} = D \cdot T$.

3. **Spectral Grid & Colorimetry:**
   - Scene accumulation buffer (`VK_FORMAT_R32G32B32A32_SFLOAT`) stores unbounded linear **CIE 1931 XYZ** radiance (`cd/m²` or scaled photometric units).
   - 16 logarithmic spectral bands span `100 nm` to `4000 nm`, geometric ratio $r = 40^{1/16} \approx 1.259299$, $\Delta \ln \lambda = 0.23055$, turning Doppler shift into uniform index translation $\Delta b = \ln(D) / 0.23055$.
   - Blackbody-to-XYZ LUT (`1024x1 RGBA32F`, $100\text{ K}$ to $10^7\text{ K}$ log-indexed) uses the **Wyman, Sloan & Shirley (2013)** CIE 1931 2° multi-lobe Gaussian CMFs and stores `(x_cie, y_cie, z_cie, log2_L_vis)`.
   - ACES Reference Gamut Compression uses expanded cyan limit `l_cyan = 1.400` (`[1.400, 1.265, 1.312]`); when ACES 2.0 Output Transform is active, standalone ACES RGC MUST be disabled automatically.

4. **Numerical Hygiene:**
   - Every pixel in the linear `RGBA32F` buffer and post-FFT output MUST satisfy `all(isfinite(rgb))`.
   - Zero `NaN` and zero `Inf` are hard gate requirements.
