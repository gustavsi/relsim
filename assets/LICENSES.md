# Scientific Data & Asset Attributions

This project's offline asset pipeline (`tools/assets/`) is designed to ingest and acknowledge the following scientific datasets and licenses:

1. **ESA Gaia Data Release 4 (Gaia DR4, Dec 2026):**
   - This work has made use of data/schemas from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium).
   - Known Issues handled in `tools/assets/build_stars_gaia_athyg.py`: NSS NULL parallax joins (`nss_acceleration_astro`, `nss_two_body_orbit`) and 120 mas crowded-field deduplication.

2. **AT-HYG Star Catalog v3.2 / v3.3 (David Nash / Astronomy Nexus):**
   - Licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** (https://codeberg.org/astronexus/athyg).
   - Used for bright-star saturation fill (`V < 4.5`) paired with Pecaut & Mamajek (2013) empirical `T_eff` / `BC_V` calibration.

3. **ESA Planck Legacy Archive (PR4 NPIPE / PR3 SMICA CMB & GNILC Galactic Dust):**
   - Based on observations obtained with Planck (http://www.esa.int/Planck), an ESA science mission with instruments and contributions directly funded by ESA Member States, NASA, and Canada.

4. **Laboratory Spectral Reflectance Libraries (100–4,000 nm, 16 log bands):**
   - **USGS Spectral Library Version 7 (splib07a):** U.S. Geological Survey Public Domain Data Series 1035.
   - **ECOSTRESS Spectral Library v1.0:** NASA/JPL Public Domain.
   - **Water Ice Optical Constants:** Warren & Brandt (2008), *J. Geophys. Res.*, 113, D14220 (continuous 4.4 nm to microwave).
   - **NASA Spacecraft Thermal Control Coatings:** Public NASA Technical Reports (TCSE / Al 6061, Kapton, Z93, Ti6Al4V, Au, Cu).

5. **Colorimetry & Atmospheric Scattering Models:**
   - CIE 1931 2° analytical multi-lobe Gaussian CMFs: Wyman, Sloan & Shirley (2013), *JCGT*.
   - Precomputed atmospheric scattering (adapted to 16 logarithmic bands): Bruneton & Neyret (2008) / Nishita.

6. **Barlow Medium** by the Barlow Project Authors, distributed under the SIL Open Font License 1.1. The license and copyright notice accompany the font in [fonts/Barlow-OFL.txt](fonts/Barlow-OFL.txt).
