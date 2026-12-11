# relsim — Free-roam relativistic space exploration

[![Platform](https://img.shields.io/badge/Platform-Linux%20x86--64-2ea44f?logo=linux&logoColor=white)](#requirements)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.4%20Core-ac162c?logo=vulkan&logoColor=white)](#architecture)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-00599c?logo=cplusplus&logoColor=white)](#build--run)
[![Slang](https://img.shields.io/badge/Shaders-Slang%20%E2%86%92%20SPIR--V%201.6-6f42c1)](#architecture)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Fly from the Helios jump gate to the cloud deck of an ocean world, plot a course to Saturn, or cross the Local Group and survey a star system in Andromeda. The native Linux cockpit combines relativistic six-axis flight with a fictional warp drive. The atlas contains **49,154 deterministic visitable systems** across the Milky Way, Andromeda and Triangulum. Each galaxy exposes 16,384 seeded systems, while the first ten per galaxy retain named guided routes.

![A surveyed ocean world viewed from the relsim cockpit](docs/screenshots/exploration_orbit.png)

## Your first flight

1. Launch `relsim` and press **G** or **View/Back** to open the navigation atlas. **Universe** opens the galaxy chart. Select a galaxy, a star system and a destination using the chart or its list.
2. For a first stop, choose **Milky Way → Sol → Earth**. **Stand-off** frames the planet from space. **Low pass** places the ship 2 km above local terrain, looking toward the horizon.
3. Press **J** or **Y** in the atlas. After a three-second charge, the cockpit turns toward the course and shows the remaining distance and travel time. Cruise speed is one light-year per second. Short routes take at least five seconds in transit. For long crossings, **RB** in the atlas cycles the travel clock through 1×, 1,000× and 100,000×. **J** or **Y** in flight cancels warp at your current position.
4. After a low pass over land, use **Y** or **L** within 15 km of the surface to lower the gear. The ship descends onto the terrain and stays parked. Use the same button to lift off. Left stick steers, the right stick looks around, and **LB/RB** bank left and right. The stick rotates the hull. In space the ship coasts on its existing course until you fire a thruster. At high speed, turning the flight path takes sustained thrust. Surface speed assist allows fast descents and progressively reduces engine speed near touchdown. L3 or U bypasses that governor.
5. Press **A** or **F** within four body radii to survey a nearby object. **Survey log** recalls discoveries across launches. Use **W/S** for thrust, steer with the arrows and toggle the cockpit with **C**. You can fly between neighboring systems under ordinary thrust, too.

![The navigation atlas with a route selected](docs/screenshots/exploration_atlas.png)

![View from the parked cockpit on Terra Nova, with trees and a cloud deck](docs/screenshots/exploration_landing.png)

### Scale and scenery

Local positions use kilometers in a double-precision system frame. System and galaxy offsets use parsecs. Warp advances the ship along the plotted displacement after the ordinary physics step. It preserves incoming proper velocity and keeps the sublight odometer independent of the fictional drive. Cruise integrates position as `dx = c u dτ` and coordinate time as `dt = γ dτ`, where `u = γβ`. The atlas reports three-dimensional distances. The system and galaxy charts compress their radial scale to keep nearby and distant targets selectable.

Sol's eight planets use mean radii and approximate orbital semimajor axes. Their phases are fixed, illustrative placements. Earth and the other world surfaces use procedural geography. Alongside Sol and the original Helios scene, the atlas includes 49,152 seeded fictional systems. Every generated system derives its star, orbital layout, planet family, radius, climate seed and surface relief from its galaxy and system address, so the same route is reproducible without a hand-authored planet list. The Local Group layout represents approximate separations. The additional catalog stars provide the surrounding sky. [JPL planetary parameters](https://ssd.jpl.nasa.gov/planets/phys_par.html) · [JPL orbital elements](https://ssd.jpl.nasa.gov/planets/approx_pos.html)

The terrain renderer and ship contact use the same relief function on rocky, frozen, desert and ocean worlds. Large-scale continental bands now shape mountain ranges and highlands that remain visible from orbit, while the close-range folds provide landing detail. The ocean-world material combines latitude, moisture, aridity and elevation into tropical forest, temperate grassland, desert, tundra, snow and alpine bands, with coastlines, water glint, layered cloud decks and aerial perspective through the atmosphere. Saturn and some generated gas giants have ring systems. Near the ground, seeded trees and rocky outcrops provide scale during landing. Exploration takes place from the ship. Helios contracts and credits can be enabled in the flight menu.

## Highlights

- **Real Einstein Special & General Relativity in Full 3D:**
  - Unconstrained 6-DOF 3D relativistic four-velocity flight ($\vec{u} = \gamma\vec{\beta}$, always obeying $v < c$) using cancellation-free rapidity math ($1-\beta = e^{-\eta}/\cosh\eta$) with wave-gated FP64 precision near the forward apex ($\gamma \ge 20$ up to $\gamma = 10^6$).
  - **Supermassive Black Hole (`Gargantua / Sgr A*`)**: Scale-invariant 3D Schwarzschild photon-geodesic integrator ($\ddot{\vec{x}} = -\frac{3}{2} R_s \frac{h^2}{r^5} \vec{x}$) with pitch-black event horizon shadow, razor-sharp $r \approx 1.5 R_s$ photon ring, relativistic Keplerian accretion disk with differential shear, gravitational redshift $\sqrt{1 - R_s/r}$, and $D^{3.2}$ Doppler beaming, plus seamless Einstein-ring lensing of the Milky Way Galactic Core.
  - **Real 3D Blazing Stars (`Helios Prime`, `Rigel Beacon`)**: Boiling photospheric convection granulation, magnetic sunspots, Eddington limb darkening, Doppler-shifted blackbody emission, and volumetric solar coronas eclipsed by foreground planets and stations.
- **True 1:1 Astrophysical Scale (FP64 Floating Origin, `1 unit = 1 km`):**
  - Fly seamlessly from an `850 m` Orbital Jump Gate to a `6,371 km` Earth-sized ocean world (with continents, specular oceans, clouds, Rayleigh atmosphere, and night-side city lights), `384,650 km` to Luna, `1.00 AU` to Helios Prime (`696,340 km`), `4.21 AU` to Gargantua (`R_s = 12,000,000 km`), `12.0 AU` through the Orion NanoVDB emission nebula, and parsecs across 65,536 3D catalog stars at real speed of light (`c = 299,792.458 km/s`).
- **3D PBR Ray-Marched Starship Bridge & Holographic Flight HUD:**
  - Dedicated Wave32 linear-HDR 3D cockpit pass (Cook-Torrance GGX brushed titanium canopy ribs, SDF ambient occlusion, 3 live glowing holographic MFD consoles casting bounce light on the bridge deck, moving throttle lever, G-force seat recoil & vibration) rendered **before** Stockham FFT optical diffraction bloom and ACES/AgX tonemapping.
  - Curved holographic flight HUD inspired by *Elite: Dangerous*, *Everspace 2*, and *No Man's Sky*: dual-unit curved speedometer (`m/s`, `km/s`, `c`), log-scale Einstein time-dilation gauge (`1s ship = Xs Earth`), top galactic compass tape, pitch ladder, retrograde flip-and-burn marker, and relativistically aberrated 3D nav target brackets (`m`, `km`, `AU`, `ly`).
- **Human-Eye Adapted Color & Native Wayland HDR10 PQ:**
  - 64-stop EV auto-exposure (`-24 .. +40 EV`) with finite dark-adapted human pupil ceiling (`Human Eye Dark-Adapted`, `Cockpit Daylight`, `Astrophotography`, `Scientific 1:1`), Stockham Radix-2 2D FFT chromatic diffraction bloom, and switchable **ACES RGC (`l_cyan = 1.400`) + AgX** or **ACES 2.0 (Hellwig 2022 JMh)**.
  - Native Wayland `wp-color-management-v1` HDR10 PQ (`A2B10G10R10_UNORM + BT.2020 ST2084` with `VK_EXT_hdr_metadata`), Extended Linear scRGB, and sRGB fallback over Vulkan 1.4 Dynamic Rendering.
- **Native SDL3 Gamepad + Procedural 48 kHz Stereo Starship Soundscape:**
  - Plug-and-play controller support (`RT`/`LT` thrust & reverse, `Left Stick` 6-DOF flight, `Right Stick` 3D cockpit head-look, `LB/RB` roll, `D-Pad` 3D strafe, `L3` surface speed assist toggle).
  - Real-time procedural stereo audio engine (zero external audio files): pressurized bridge reactor ambience, main fusion drive roar, Lorentz warp harmonic resonance scaling with $\beta$ & $\gamma$, retro-thruster hiss, stereo-panned RCS puffs, and cockpit chimes.

---

## 1:1 Cosmic Scale Reference

| Body | Real Radius | Distance from Spawn | Scale |
| :--- | ---: | ---: | :--- |
| **Orbital Jump Gate** | `850 m` ring | `2.4 km` | Station-scale orbital frame |
| **Terra Nova (Earth)** | `6,371 km` | `21,880 km` | High Earth orbit |
| **Luna (Moon)** | `1,737 km` | `384,650 km` | Real Earth–Moon distance (`1.28` light-sec) |
| **Ares IV (Mars)** | `3,390 km` | `0.52 AU` (`78M km`) | Real interplanetary Mars distance |
| **Helios Prime (G2V Sun)** | `696,340 km` | `1.000 AU` (`149.6M km`) | `109×` Earth (`0.53°` apparent diameter) |
| **Gargantua (Sgr A\*)** | `12,000,000 km` ($R_s$) | `4.21 AU` (`630M km`) | `1,883×` Earth / `17.2×` Sun (`1.0 AU` accretion disk) |
| **Orion Nebula** | `5.0 × 3.2 × 4.5 AU` | `12.0 AU` (`1.8B km`) | Sparse 10-line ionized emission volume |
| **Rigel Beacon (B8Ia)** | `54,000,000 km` | `18.0 AU` (`2.7B km`) | `78×` Sun blue supergiant |

---

## Flight Controls

| Action | Gamepad (SDL3) | Keyboard / Mouse |
| :--- | :--- | :--- |
| **Accelerate / Brake & Reverse** | **RT** / **LT** | **W** / **S** |
| **Fly / Steer 3D (Pitch & Yaw)** | **Left Stick** | **A/D** + **Arrow Keys** |
| **Roll Spaceship** | **LB** / **RB** | **Q** / **E** |
| **3D RCS Strafe (Up/Down/L/R)** | **D-Pad** | **Space** / **Left Ctrl** |
| **Pilot Head-Look in 3D Cabin** | **Right Stick** (**R3** recenter) | **Left-Drag** (**R** recenter) |
| **Toggle surface speed assist** | **L3** | **U** |
| **Survey / discovery scanner** | **A** | **F** |
| **Fire Twin Pulse Lasers** | **X** (hold) | **Right-Click** (hold) |
| **Emergency Full Stop ($\beta=0$)** | **B** | **B** or menu button |
| **Toggle 3D Cockpit & HUD** | Menu | **C** |
| **Cycle Eye Adaptation Mode** | Menu | **V** |
| **Land / take off** | **Y** | **L** |
| **Return to Home Star System** | Menu button | **Home** |
| **Navigation atlas** | **Back / View** | **G** |
| **Browse atlas** | **D-pad** selects, **A** opens, **B/LB** goes up, **X** changes approach | Chart or list |
| **Engage / cancel plotted warp** | **Y** in atlas or during travel | **J** |
| **Flight Menu & Physics Lab** | **Start** | **Tab** or **H** |
| **Telephoto Zoom ($90^\circ \to 0.001^\circ$)** | — | **Scroll Wheel** |
| **Mute / Unmute Audio** | Menu | **M** |

---

## Requirements

- **OS:** Native Linux x86-64 (tested on Fedora 44, Wayland HDR + Mesa RADV 26.2.8).
- **GPU:** Vulkan 1.4 GPU with `VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, `VK_KHR_buffer_device_address`, `shaderFloat64`, `shaderFloat16`, `shaderInt16`, and Wave32/Wave64 subgroup control (calibrated on **AMD Radeon RX 9060 XT / RDNA 4 / GFX1200**).
- **Toolchain:** GCC 14+ or Clang 19+ (C++23), CMake 3.28+, Ninja, `SDL3`, `spirv-val` (`spirv-tools`), and **Slang `v2026.23.1`** (`slangc` in `third_party/slang/bin/slangc` or `PATH`).
- **Build-time FetchContent Dependencies:** `volk`, `VMA`, `vk-bootstrap`, `glm`, `nlohmann_json`, `stb`, `tinyexr`, `imgui` (automatically fetched by CMake).

---

## Build & Run

### 1. Install Slang (`v2026.23.1`)
Place the official Linux x86-64 Slang release in `third_party/slang/` (so `third_party/slang/bin/slangc` exists), or pass `-DSLANGC_EXECUTABLE=/path/to/slangc`.

### 2. Configure & Build
```bash
# Release build (-O3 -march=native, recommended for interactive flight & benchmarks)
cmake --preset linux-release-radv
cmake --build --preset linux-release-radv

# Debug build (with Vulkan Validation Layers + Synchronization Validation)
cmake --preset linux-debug-vvl
cmake --build --preset linux-debug-vvl
```

### 3. Launch Interactive Spaceship Simulator
```bash
# Auto-negotiate Wayland HDR10 PQ (falls back cleanly to Extended Linear or sRGB)
./build/linux-release-radv/relsim

# Optional flags
# VSync uses FIFO by default. Pass --no-vsync to request an unlocked presentation mode.
./build/linux-release-radv/relsim --force-hdr-mode=sdr
./build/linux-release-radv/relsim --width=2560 --height=1440
```

---

To create a relocatable Linux game directory after building, run `cmake --install build/linux-release-radv --prefix ./out/relsim` and launch `./out/relsim/relsim`. The installed build uses the adjacent `assets/` and `shaders/` directories.

## Architecture & Performance (RX 9060 XT / RDNA 4)

All compute shaders are authored in **Slang**, compiled directly to **SPIR-V 1.6**, validated at build time with `spirv-val --target-env vulkan1.4`, and audited with `RADV_DEBUG=shaderstats` (**0 VGPR spills**, **0 SGPR spills** across all pipelines):

| Pass | Wave | Role |
| :--- | :---: | :--- |
| `primary_ray_wave32` | 32 | Inline `VK_KHR_ray_query` (static + up to 8 $S_{\text{obj}}$ moving BVH8 TLAS groups), analytic planets/stars, 16-band reflectance & atmosphere, Planck CMB/dust, wave-gated FP64 boost |
| `ssaa_adaptive_4x4` | 32 | Indirect 4×4 Halton + Mitchell–Netravali resolve on high-gradient / high-Doppler 8×8 edge tiles |
| `nebula_vdb_wave32` | 32 | 2-level sparse HDDA volume marcher with 10 ionized optical/IR emission lines |
| `star_catalog_wave64` | 64 | 65,536-star 3D catalog culler, forward aberration, 16×16 tiled 4 KB LDS dual-lobe Airy PSF splatter |
| `blackhole_gr_wave32` | 32 | Scale-invariant Schwarzschild null-geodesic lensing, Doppler Keplerian accretion disk, Milky Way Core & solar coronas |
| `cockpit_3d_pbr` | 32 | Linear-HDR 3D PBR ray-marched starship bridge interior, 3 live holographic MFDs & canopy HUD |
| `ev_histogram_wave64` | 64 | 256-bin 64-stop EV histogram (`[20%, 95%]` trimmed) with human-eye pupil adaptation ceiling |
| `bloom_fft_wave64` | 64 | 1024×512×3 Stockham Radix-2 2D FFT chromatic Airy + 6-vane aperture diffraction bloom |
| `color_hdr_wave64` | 64 | ACES RGC (`l_cyan=1.400`) + AgX or ACES 2.0 (Hellwig JMh + 362-entry cusp LUTs) → sRGB / HDR10 PQ / scRGB |

### Original simulator throughput, before the exploration renderer (`AMD Radeon RX 9060 XT`, Mesa RADV 26.2.8)
- **1440p (`2560×1440`):** `3.397 ms` median (**294.4 FPS** — target $\le 6.94\text{ ms}$)
- **4K (`3840×2160`):** `4.989 ms` median (**200.5 FPS** — target $\le 16.67\text{ ms}$)
- **1080p Full Interactive Bridge + Black Hole + Cockpit (`1920×1080`):** ~`4.7 ms` (**~210 FPS**, `165 MB` VRAM)

---

## Verification Suite (`--headless --verify`)

`relsim` includes a zero-WSI headless verification suite. The original simulator reference measurements below were captured under Vulkan Validation Layers + Synchronization Validation (`VVL errors = 0`, `NaN = 0`, `Inf = 0`):

```bash
# Run CPU physics unit tests
ctest --preset linux-debug-vvl --output-on-failure

# Run all 5 mandatory headless GPU physics gates (writes artifacts/verify.json + contact sheets)
./build/linux-debug-vvl/relsim --headless --verify

# Run 1440p & 4K throughput benchmark
./build/linux-release-radv/relsim --headless --verify --gate=perfbench --no-vvl
```

| Gate | Metric | Tolerance | Verified Result |
| :--- | :--- | :--- | :--- |
| **1. Sanity** | `NaN`, `Inf`, `VVL`, FFT impulse energy conservation | `0`, `< 0.1%` | `0`, `0.0002%` (**PASS**) |
| **2. Dead-Stop ($\beta=0$)** | Pinhole error, $\|D-1\|$, G2V 5778 K CIE $xy$ & flux | `< 0.1 px`, `< 1e-6`, `< 0.0005`, `±0.2%` | `0.000 px`, `0.0`, `0.00000`, `0.000%` (**PASS**) |
| **3. Terrell–Penrose ($\beta=0.9$)** | Circularity & forward shift angle | `1.000 ± 0.005`, `62.81° ± 0.05°` | `1.0001`, `62.809°` (**PASS**) |
| **4. Extreme-$\gamma$ ($\gamma=7071$)** | CMB CIE $xy$ across $\gamma \in \{147, 1060, 7071\}$ | $\Delta xy \le 0.003$ | `max Δxy = 0.00034` (**PASS**) |
| **5. Rindler Freezing ($1g$)** | Flux vs $e^{-4g\tau/c}$, retarded time $t_{\text{ret}}$ | `≤ 0.5%`, `< 1e-5 yr` | `0.0000%`, `2.1e-8 yr` (**PASS**) |

![5 Mandatory Headless Physics Verification Gates](docs/screenshots/verification_gates.png)

---

## Scientific Assets & Licensing

- The Barlow interface font is distributed under the SIL Open Font License 1.1. See [the font license](assets/fonts/Barlow-OFL.txt).
- All binary scientific assets in `assets/` are generated reproducibly by `tools/assets/build_all_assets.py` (with SHA-256 verification in `tools/assets/manifest.sha256` and full dataset attributions in [`assets/LICENSES.md`](assets/LICENSES.md)).
- This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) for full terms.
