# Vulkan 1.4 & Mesa RADV (GFX1200 / RDNA 4) Engineering Rules

1. **Vulkan 1.4 Core Baseline:**
   - Require Vulkan 1.4 physical device (`apiVersion >= VK_API_VERSION_1_4`).
   - Enable `dynamicRendering`, `synchronization2`, `timelineSemaphore`, `bufferDeviceAddress`, `descriptorIndexing`, `scalarBlockLayout`, `subgroupSizeControl`, `computeFullSubgroups`, `pushDescriptor`, `shaderFloat64`, `shaderInt64`, and `shaderSignedZeroInfNanPreserveFloat32`.
   - Never use legacy `VkRenderPass` or `VkFramebuffer`.
   - Keep push constants strictly `<= 256` bytes (resident in SGPRs on RDNA 4).

2. **Ray Tracing & Acceleration Structures:**
   - Use **compute-first `VK_KHR_ray_query`** (`RayQuery.TraceRayInline()`) exclusively; do not use `VK_KHR_ray_tracing_pipeline` / SBT.
   - Build all BLAS and TLAS **exclusively on the GPU** via `vkCmdBuildAccelerationStructuresKHR` (host AS builds are deprecated). Compact static BLAS with `PREFER_FAST_TRACE | ALLOW_COMPACTION`.

3. **Explicit Wavefront Control & Register Budgets (ACO / GFX12):**
   - Always compile Slang with `-target spirv -profile spirv_1_6 -emit-spirv-directly -matrix-layout-column-major` and validate every `.spv` with `spirv-val --target-env vulkan1.4`.
   - Explicitly pin subgroup size on every compute pipeline using `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` and `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`:
     - **Wave32:** Primary ray-query, adaptive 4x4 SSAA, NanoVDB volumetric traversal.
     - **Wave64:** Star catalog culling/splatting, 64-stop EV histogram, full-screen post-processing.
   - Keep critical Wave32 kernels at **`<= 96 VGPRs`** and **`0 spills`**, and workgroup LDS **`<= 16 KB/WG`**. Audit with `RADV_DEBUG=shaderstats`.

4. **Targeted FP64 Budget (`< 0.20 ms` / frame):**
   - RDNA 4 FP64 runs at 1/32 FP32 rate (~443.8 GFLOPS on RX 9060 XT).
   - Confine `double` arithmetic strictly to the pre-projected velocity-basis ray boost kernel (`~26 FLOPs/px`) fed via SGPR push constants, gated globally (`gamma >= 20 || fov < 2°`) and per-wave (`WaveActiveAnyTrue(cos_t_approx > 0.995)`).
   - Downcast `d_rest` and `doppler` immediately to `float` before BVH8 traversal, texture sampling, or shading.

5. **Headless Zero-WSI Execution:**
   - `--headless --verify` must NEVER initialize SDL3 or request `VK_KHR_surface` / `VK_KHR_swapchain`.
   - Always activate `VK_LAYER_KHRONOS_validation` and `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` during `--verify`, failing immediately if any validation error occurs.
