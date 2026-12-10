#!/usr/bin/env python3
"""Run all offline scientific asset generators deterministically and write manifest.sha256."""

import hashlib
import os
import subprocess
import sys

ASSETS = [
    ("build_stars_gaia_athyg.py",    ["--out", "assets/stars_catalog.bin", "--count", "65536"]),
    ("build_planck_octahedral.py",   ["--size", "1024", "--out-cmb", "assets/planck_cmb_oct.ktx2", "--out-dust", "assets/planck_dust_oct.ktx2"]),
    ("build_reflectance_16band.py",  ["--out", "assets/materials_16band.ktx2", "--meta", "assets/materials_16band_meta.json"]),
    ("build_blackbody_lut.py",       ["--out", "assets/blackbody_lut_1024.ktx2"]),
    ("build_nebula_nvdb.py",         ["--out", "assets/nebula_orion.svdb", "--bricks", "8"]),
]

OUTPUT_FILES = [
    "assets/stars_catalog.bin",
    "assets/planck_cmb_oct.ktx2",
    "assets/planck_dust_oct.ktx2",
    "assets/materials_16band.ktx2",
    "assets/materials_16band_meta.json",
    "assets/blackbody_lut_1024.ktx2",
    "assets/nebula_orion.svdb",
]


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for script, args in ASSETS:
        cmd = [sys.executable, os.path.join(script_dir, script)] + args
        subprocess.run(cmd, check=True)

    manifest_path = os.path.join(script_dir, "manifest.sha256")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for path in OUTPUT_FILES:
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()
            mf.write(f"{h}  {path}\n")
    print(f"[build_all_assets] Updated {manifest_path} ({len(OUTPUT_FILES)} verified assets).")


if __name__ == "__main__":
    main()
