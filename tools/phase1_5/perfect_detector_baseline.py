"""Synthetic noisy-detector baseline.

Loads Phase 1 session perfect 3D keypoints (joint_3d_gt), adds controlled
per-keypoint Gaussian noise to simulate detector accuracies, re-runs mapping,
computes pos/rot err vs unperturbed mapping output. Answers: how sensitive is
the mapping to keypoint noise, and what detector accuracy would be needed for
Phase 1 rot_err to drop into the < 15deg acceptance band.

Run on remote (after scp): .venv/bin/python scratch/perfect_detector_baseline.py
"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/zhewen/robo/dexycb_pipeline"))

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from dexycb_pipeline.mapping import (
    chirality_flip_if_left,
    compute_ip_detect_R,
    compute_position,
)

GT_H5 = os.path.expanduser(
    "~/zhewen/robo/dexycb_pipeline/outputs/20200709_141754_836212060125_gt.h5"
)
N_SEEDS = 20  # noise realizations per condition

# ---- Load GT keypoints + valid mask ----
with h5py.File(GT_H5, "r") as f:
    L3_gt = f["landmarks_3d/L3_metric"][...]   # (N, 21, 3)
    kp_valid = f["landmarks_3d/valid"][...]    # (N, 21)
    mano_side = f["/meta"].attrs["mano_side"]

N = len(L3_gt)


def run_mapping_on(L3):
    """Per-frame mapping. Frame-level valid mirrors pipeline.py:
    anchors [0,4,8] + ratio refs [12,16] valid AND mapping not degraded.
    """
    pos = np.zeros((N, 3))
    Rs = np.zeros((N, 3, 3))
    valid = np.zeros(N, dtype=bool)
    for i in range(N):
        if not kp_valid[i, [0, 4, 8, 12, 16]].all():
            continue
        R_i, deg = compute_ip_detect_R(L3[i])
        if R_i is None or deg:
            continue
        Rs[i] = chirality_flip_if_left(R_i, mano_side)
        pos[i] = compute_position(L3[i])
        valid[i] = True
    return pos, Rs, valid


# Reference = mapping(perfect L3) — eliminates dependency on H5 smoothing.
pos_ref, R_ref, val_ref = run_mapping_on(L3_gt)
print(f"reference: {val_ref.sum()} / {N} frames valid (perfect-input mapping)")
print()


def eval_against_ref(pos, Rs, valid):
    pair = valid & val_ref
    pos_err = np.full(N, np.nan)
    rot_err = np.full(N, np.nan)
    if not pair.any():
        return pos_err, rot_err
    pos_err[pair] = np.linalg.norm(pos[pair] - pos_ref[pair], axis=1)
    for i in np.where(pair)[0]:
        rdiff = Rs[i] @ R_ref[i].T
        rot_err[i] = float(
            np.linalg.norm(Rotation.from_matrix(rdiff).as_rotvec())
        ) * 180.0 / np.pi
    return pos_err, rot_err


# Per-keypoint MP empirical medians (mm) from scratch/keypoint_err.py output.
# 这是用 frame-level median 当 sigma 的近似 (heavy-tail underestimate).
MP_EMPIRICAL_MEDIANS_MM = np.array([
    33.8,   # 0  wrist
    49.9,   # 1  thumb_cmc
    68.2,   # 2  thumb_mcp
    88.4,   # 3  thumb_ip
    103.9,  # 4  thumb_tip
    15.5,   # 5  index_mcp
    5.0,    # 6  index_pip
    4.1,    # 7  index_dip
    10.4,   # 8  index_tip
    17.5,   # 9  middle_mcp
    4.1,    # 10 middle_pip
    3.7,    # 11 middle_dip
    8.7,    # 12 middle_tip
    13.6,   # 13 ring_mcp
    6.4,    # 14 ring_pip
    6.3,    # 15 ring_dip
    7.5,    # 16 ring_tip
    11.7,   # 17 pinky_mcp
    8.8,    # 18 pinky_pip
    8.7,    # 19 pinky_dip
    7.1,    # 20 pinky_tip
])

THUMB_KPS = [1, 2, 3, 4]


def sigma_uniform(s_mm):
    return np.full(21, float(s_mm))


def sigma_thumb_only(thumb_mm, other_mm):
    s = np.full(21, float(other_mm))
    s[THUMB_KPS] = float(thumb_mm)
    return s


CONDITIONS = [
    ("uniform_5mm",            sigma_uniform(5.0)),
    ("uniform_10mm",           sigma_uniform(10.0)),
    ("uniform_20mm",           sigma_uniform(20.0)),
    ("uniform_30mm",           sigma_uniform(30.0)),
    ("thumb_50_other_5",       sigma_thumb_only(50.0, 5.0)),
    ("thumb_100_other_5",      sigma_thumb_only(100.0, 5.0)),
    ("thumb_only_50_other_0",  sigma_thumb_only(50.0, 0.0)),
    ("thumb_only_100_other_0", sigma_thumb_only(100.0, 0.0)),
    ("mp_empirical_median",    MP_EMPIRICAL_MEDIANS_MM),
]

# ---- Sanity: zero noise reproduces reference exactly ----
sanity_pos, sanity_rot = eval_against_ref(pos_ref, R_ref, val_ref)
assert np.nanmax(sanity_pos) < 1e-12 and np.nanmax(sanity_rot) < 1e-6, "sanity failed"

print(
    f"{'condition':<24} {'n_avg':>6} {'kept':>5}   "
    f"{'pos_med':>8} {'pos_mean':>9} {'pos_p90':>8}   "
    f"{'rot_med':>8} {'rot_mean':>9} {'rot_p90':>8}"
)
print(
    f"{'':<24} {'':>6} {'frac':>5}   "
    f"{'(cm)':>8} {'(cm)':>9} {'(cm)':>8}   "
    f"{'(deg)':>8} {'(deg)':>9} {'(deg)':>8}"
)
print("-" * 110)

for name, sigma_mm in CONDITIONS:
    sigma_m = sigma_mm / 1000.0
    pos_arr_all = []
    rot_arr_all = []
    n_valid_per_seed = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        noise = rng.normal(scale=sigma_m[None, :, None], size=L3_gt.shape)
        L3_pert = L3_gt + noise
        pos, Rs, val = run_mapping_on(L3_pert)
        pos_err, rot_err = eval_against_ref(pos, Rs, val)
        pos_arr_all.append(pos_err[np.isfinite(pos_err)])
        rot_arr_all.append(rot_err[np.isfinite(rot_err)])
        n_valid_per_seed.append(val.sum())

    pos_arr = np.concatenate(pos_arr_all)
    rot_arr = np.concatenate(rot_arr_all)
    n_avg = float(np.mean(n_valid_per_seed))
    kept_frac = n_avg / val_ref.sum() if val_ref.sum() > 0 else 0.0
    pos_cm = pos_arr * 100.0

    print(
        f"{name:<24} {n_avg:>6.1f} {kept_frac:>5.2f}   "
        f"{np.median(pos_cm):>8.2f} {np.mean(pos_cm):>9.2f} {np.percentile(pos_cm, 90):>8.2f}   "
        f"{np.median(rot_arr):>8.1f} {np.mean(rot_arr):>9.1f} {np.percentile(rot_arr, 90):>8.1f}"
    )

print()
print("Phase 1 actual MP (for reference):  pos_med=4.90cm  rot_med=112.8°")
print(f"Acceptance bound:                   pos < 5cm,    rot < 15°")
