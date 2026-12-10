# relsim — Relativistic Vision & Time Dilation Simulator (Linux x86-64 / Vulkan 1.4 / RDNA 4)

## Mission & Platform Policy
- **Target:** Native Linux x86-64 only (`AMD Radeon RX 9060 XT`, Navi 44 / GFX1200, Mesa RADV 26.x + ACO).
- **Zero Non-Linux Fallbacks:** Do NOT add Windows, macOS, DX12, Metal, or MoltenVK compatibility layers.
- **Baseline:** C++23 + Vulkan 1.4 core (`volk`, `VMA` with BDA, `vk-bootstrap`, `SDL3`, `Dear ImGui` over Dynamic Rendering) + **Slang** compiled directly to **SPIR-V 1.6** validated by `spirv-val --target-env vulkan1.4`.

## Architecture Rules
See persistent rules in:
- `.agents/rules/vulkan-radv.md` — Vulkan 1.4, RADV GFX12 Wave32/Wave64, VGPR/LDS budgets, GPU-only BVH builds, FP64 < 0.20 ms budget.
- `.agents/rules/physics-invariants.md` — Rapidity cancellation-free math, 16 log spectral bands, CIE 1931 2° Wyman-Sloan-Shirley colorimetry, NaN/Inf invariants.

## Standard Commands
```bash
# Configure & build (Debug + VVL + Sync Validation)
cmake --preset linux-debug-vvl
cmake --build --preset linux-debug-vvl

# Configure & build (Release RADV -O3 -march=native)
cmake --preset linux-release-radv
cmake --build --preset linux-release-radv

# Run CPU unit tests
ctest --preset linux-debug-vvl --output-on-failure

# Run headless GPU verification (zero WSI, VVL + Sync Validation active)
./build/linux-debug-vvl/relsim --headless --verify

# Audit RADV ACO shader statistics (VGPRs <= 96, zero spills on Wave32 kernels)
RADV_DEBUG=shaderstats ./build/linux-release-radv/relsim --headless --verify --gate=sanity
```

## Mandatory Verification Gates (`--headless --verify`)
Every milestone change must keep all implemented gates passing with **zero VVL/Sync Validation errors**, **zero NaNs/Infs**, and **zero VGPR spills**:
1. **Sanity:** Mixed scene (`BVH8` + analytic sphere + star), `NaN == 0`, `Inf == 0`, `VVL_errors == 0`.
2. **Dead-Stop ($\beta = 0$):** Pinhole accuracy `< 0.1 px`, `|D - 1| < 1e-6`, G2V (`5778 K`, `10 pc`) CIE `xy` error `< 0.0005` & linear flux `±0.2%`.
3. **Terrell-Penrose ($\beta = 0.9$, $R/d = 1/3$):** Circularity `1.000 ± 0.005`, forward shift `62.81° ± 0.05°`.
4. **Extreme-$\gamma$ ($\gamma = 7071$):** CMB CIE `xy` at $\gamma \in \{147, 1060, 7071\}$ within $\Delta xy \le 0.003$.
5. **Rindler Freezing ($1g$):** Flux vs $e^{-4g\tau/c}$ within `0.5%` (`0.01 EV`), $t_{\text{ret}}$ error `< 1e-5 yr`.
