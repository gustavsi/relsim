#!/usr/bin/env python3
"""Offline 1024x1 RGBA32F Blackbody-to-CIE-XYZ LUT Builder (Wyman, Sloan & Shirley 2013)."""

import argparse
import hashlib
import os
import numpy as np
from ktx2_io import VK_FORMAT_R32G32B32A32_SFLOAT, write_ktx2_2d

H_PLANCK = 6.62607015e-34
C_LIGHT  = 299792458.0
K_BOLTZ  = 1.380649e-23
K_CD     = 683.002


def x_fit_1931(w: np.ndarray) -> np.ndarray:
    t1 = (w - 442.0) * np.where(w < 442.0, 0.0624, 0.0374)
    t2 = (w - 599.8) * np.where(w < 599.8, 0.0264, 0.0323)
    t3 = (w - 501.1) * np.where(w < 501.1, 0.0490, 0.0382)
    return 0.362 * np.exp(-0.5 * t1 * t1) + 1.056 * np.exp(-0.5 * t2 * t2) - 0.065 * np.exp(-0.5 * t3 * t3)


def y_fit_1931(w: np.ndarray) -> np.ndarray:
    t1 = (w - 568.8) * np.where(w < 568.8, 0.0213, 0.0247)
    t2 = (w - 530.9) * np.where(w < 530.9, 0.0613, 0.0322)
    return 0.821 * np.exp(-0.5 * t1 * t1) + 0.286 * np.exp(-0.5 * t2 * t2)


def z_fit_1931(w: np.ndarray) -> np.ndarray:
    t1 = (w - 437.0) * np.where(w < 437.0, 0.0845, 0.0278)
    t2 = (w - 459.0) * np.where(w < 459.0, 0.0385, 0.0725)
    return 1.217 * np.exp(-0.5 * t1 * t1) + 0.681 * np.exp(-0.5 * t2 * t2)


def build_lut(size: int = 1024) -> np.ndarray:
    w = np.linspace(360.0, 830.0, 941)
    lam = w * 1e-9
    xf, yf, zf = x_fit_1931(w), y_fit_1931(w), z_fit_1931(w)
    c1 = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT
    c2 = (H_PLANCK * C_LIGHT) / K_BOLTZ

    out = np.zeros((1, size, 4), dtype=np.float32)
    for i in range(size):
        u = i / float(size - 1)
        temp_k = 10.0 ** (2.0 + u * 5.0)  # 100 K .. 1e7 K
        arg = c2 / (lam * temp_k)
        B = np.where(arg < 700.0, c1 / ((lam ** 5) * np.expm1(np.minimum(arg, 700.0))), 0.0)
        X = np.trapezoid(B * xf, lam)
        Y = np.trapezoid(B * yf, lam)
        Z = np.trapezoid(B * zf, lam)
        S = X + Y + Z
        if S > 0.0:
            x_c, y_c, z_c = X / S, Y / S, Z / S
        else:
            x_c, y_c, z_c = 0.7347, 0.2653, 0.0
        L_vis = K_CD * Y
        log2_L = np.log2(L_vis) if L_vis > 0.0 else -120.0
        out[0, i] = [x_c, y_c, z_c, log2_L]
    return out


def main():
    ap = argparse.ArgumentParser(description="Build 1024x1 RGBA32F blackbody LUT KTX2.")
    ap.add_argument("--out", default="assets/blackbody_lut_1024.ktx2")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    lut = build_lut(1024)
    write_ktx2_2d(args.out, VK_FORMAT_R32G32B32A32_SFLOAT, [lut])
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"[build_blackbody] Wrote 1024x1 RGBA32F LUT -> {args.out} sha256={sha[:16]}...")


if __name__ == "__main__":
    main()
