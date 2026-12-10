---
description: Compile Slang shaders (validated with spirv-val), build C++23 relsim, run CPU tests, execute --headless --verify, and audit RADV shaderstats.
---

# Build and Verify Workflow

1. Configure and compile the Debug + VVL preset (automatically runs `slangc` -> SPIR-V 1.6 -> `spirv-val --target-env vulkan1.4`):
   ```bash
   cmake --preset linux-debug-vvl
   cmake --build --preset linux-debug-vvl
   ```
2. Run CPU physics/colorimetry unit tests:
   ```bash
   ctest --preset linux-debug-vvl --output-on-failure
   ```
3. Execute headless GPU verification with Vulkan Validation Layers + Synchronization Validation enabled:
   ```bash
   ./build/linux-debug-vvl/relsim --headless --verify
   ```
4. Inspect `artifacts/verify.json`, `artifacts/contact_sheet_verify.png`, and `artifacts/contact_sheet_linear.exr` to confirm every gate reports `PASS`, `vvl_errors == 0`, `nan_count == 0`, and `inf_count == 0`.
5. Build Release RADV and audit ACO VGPR/spill statistics:
   ```bash
   cmake --preset linux-release-radv
   cmake --build --preset linux-release-radv
   RADV_DEBUG=shaderstats ./build/linux-release-radv/relsim --headless --verify --gate=sanity
   ```
