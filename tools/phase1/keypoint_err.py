"""Per-keypoint error: MP lifted L3 vs DexYCB GT joint_3d."""
import h5py
import numpy as np

GT = "/home/nyuair/zhewen/robo/dexycb_pipeline/outputs/h5/gt/20200709_141754_836212060125_gt.h5"
MP = "/home/nyuair/zhewen/robo/dexycb_pipeline/outputs/h5/mediapipe/20200709_141754_836212060125_mediapipe.h5"

fg = h5py.File(GT, "r")
fm = h5py.File(MP, "r")

L3g = fg["landmarks_3d/L3_metric"][...]    # (N, 21, 3) GT
L3m = fm["landmarks_3d/L3_metric"][...]    # (N, 21, 3) MP-lifted
vg = fg["landmarks_3d/valid"][...]          # (N, 21)
vm = fm["landmarks_3d/valid"][...]

# 每帧每 kp 的 3D 距离
diff = np.linalg.norm(L3m - L3g, axis=2) * 1000   # → mm  (N, 21)
both_valid = vg & vm                                 # (N, 21)
diff_v = np.where(both_valid, diff, np.nan)

# Per-keypoint stats (across all frames where both valid)
KP_NAMES = ["wrist",
            "thumb_cmc", "thumb_mcp", "thumb_ip",  "thumb_tip",
            "index_mcp", "index_pip", "index_dip", "index_tip",
            "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
            "ring_mcp",   "ring_pip",   "ring_dip",   "ring_tip",
            "pinky_mcp",  "pinky_pip",  "pinky_dip",  "pinky_tip"]

print(f"Total valid keypoint pairs: {int(both_valid.sum())} / {both_valid.size}")
print()
print(f"{'idx':>3} {'name':<14} {'n':>5} {'med':>7} {'mean':>7} {'p90':>7} {'max':>7}  {'N_valid_per_kp':>14}")
for j in range(21):
    valid_j = both_valid[:, j]
    if not valid_j.any():
        print(f"{j:3d} {KP_NAMES[j]:<14}  no valid pairs")
        continue
    d = diff[valid_j, j]
    print(f"{j:3d} {KP_NAMES[j]:<14} {int(valid_j.sum()):5d} {np.median(d):7.1f} "
          f"{np.mean(d):7.1f} {np.percentile(d, 90):7.1f} {np.max(d):7.1f}")

print()
print("=== Per-frame mean keypoint err (over valid keypoints in that frame) ===")
per_frame_mean = np.nanmean(diff_v, axis=1)
n_valid_kp_per_frame = both_valid.sum(axis=1)
print(f"frame: mean_err_mm  (N valid kpts in that frame)")
for i in range(len(per_frame_mean)):
    if n_valid_kp_per_frame[i] >= 1:
        print(f"  {i:3d}: {per_frame_mean[i]:7.1f} mm  (n={n_valid_kp_per_frame[i]})")

print()
print("=== Aggregate (all valid kpt-pairs) ===")
all_d = diff[both_valid]
print(f"  n_pairs = {len(all_d)}")
print(f"  median  = {np.median(all_d):.1f} mm")
print(f"  mean    = {np.mean(all_d):.1f} mm")
print(f"  p90     = {np.percentile(all_d, 90):.1f} mm")
print(f"  p99     = {np.percentile(all_d, 99):.1f} mm")
print(f"  max     = {np.max(all_d):.1f} mm")
