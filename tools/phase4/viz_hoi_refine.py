"""Step 7 viz: HOI refine raw vs refined EE pose + loss diagnostic.

输入: refined H5 (refine_hoi.py 跑过, 含 position / quat_xyzw + position_refined
/ quat_refined_xyzw + hoi_delta_se3 + hoi_loss).

输出 PNG 6 row 共享 X 轴 (frame_idx):
  row 1: position 3 channels (m), raw 实线 + refined 虚线
  row 2: |Δposition| (mm) per frame
  row 3: rotation diff (deg) per frame, raw vs refined quat
  row 4: |δt| (mm) + |δω| (deg) per frame, hoi_delta_se3 大小
  row 5: hoi_loss 3 列 [L_c, L_p, L_t] stacked area
  row 6: gripper signals raw vs contact (如有)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, required=True,
                    help="refine_hoi.py 跑过的 H5 (含 position_refined 等)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with h5py.File(args.h5, "r") as f:
        frame_idx = f["timesteps/frame_idx"][...]
        position = f["handpose/position"][...]
        quat_xyzw = f["handpose/quat_xyzw"][...]
        gripper_raw = f["handpose/gripper"][...]
        if "handpose/position_refined" not in f:
            raise SystemExit(
                f"{args.h5} 没有 /handpose/position_refined; 先跑 refine_hoi.py"
            )
        position_ref = f["handpose/position_refined"][...]
        quat_ref = f["handpose/quat_refined_xyzw"][...]
        delta_se3 = f["handpose/hoi_delta_se3"][...]   # (T, 6)
        hoi_loss = f["handpose/hoi_loss"][...]          # (T, 3)
        gripper_contact = (
            f["handpose/gripper_contact"][...]
            if "handpose/gripper_contact" in f else None
        )
        min_dist = (
            f["handpose/min_hand_obj_dist"][...]
            if "handpose/min_hand_obj_dist" in f else None
        )
        meta = dict(f["meta"].attrs)

    T = len(frame_idx)
    # Δposition (mm). NaN-safe.
    delta_pos = np.linalg.norm(position - position_ref, axis=-1) * 1000.0

    # Rotation diff (deg). raw vs refined quat. NaN identity → 0.
    R_raw = Rotation.from_quat(quat_xyzw)
    R_ref = Rotation.from_quat(quat_ref)
    R_rel = R_raw * R_ref.inv()
    rot_diff_deg = np.degrees(R_rel.magnitude())

    # |δt| mm and |δω| deg per frame
    dt_mm = np.linalg.norm(delta_se3[:, 3:], axis=-1) * 1000.0
    dw_deg = np.degrees(np.linalg.norm(delta_se3[:, :3], axis=-1))

    fig, axes = plt.subplots(6, 1, figsize=(13, 13), sharex=True)

    # row 1: position 3 channels
    for i, c in enumerate(["x", "y", "z"]):
        axes[0].plot(frame_idx, position[:, i], label=f"raw {c}",
                     color=f"C{i}", lw=1.2)
        axes[0].plot(frame_idx, position_ref[:, i], label=f"ref {c}",
                     color=f"C{i}", lw=1.2, ls="--")
    axes[0].set_ylabel("position (m)")
    axes[0].legend(loc="upper right", fontsize=7, ncol=2)
    axes[0].grid(alpha=0.3)

    # row 2: |Δposition|
    axes[1].plot(frame_idx, delta_pos, color="tab:purple", lw=1.2)
    axes[1].set_ylabel("|Δposition| (mm)")
    axes[1].grid(alpha=0.3)

    # row 3: rotation diff
    axes[2].plot(frame_idx, rot_diff_deg, color="tab:orange", lw=1.2)
    axes[2].set_ylabel("|ΔR| (deg)")
    axes[2].grid(alpha=0.3)

    # row 4: |δt|, |δω|
    axes[3].plot(frame_idx, dt_mm, color="tab:blue", lw=1.2, label="|δt| (mm)")
    ax3b = axes[3].twinx()
    ax3b.plot(frame_idx, dw_deg, color="tab:red", lw=1.0, label="|δω| (deg)")
    axes[3].set_ylabel("|δt| (mm)", color="tab:blue")
    ax3b.set_ylabel("|δω| (deg)", color="tab:red")
    axes[3].grid(alpha=0.3)

    # row 5: hoi_loss stacked
    axes[4].stackplot(
        frame_idx, hoi_loss[:, 0], hoi_loss[:, 1], hoi_loss[:, 2],
        labels=["L_contact", "L_pen", "L_temp"],
        colors=["tab:green", "tab:red", "tab:gray"], alpha=0.7,
    )
    axes[4].set_ylabel("hoi_loss")
    axes[4].legend(loc="upper right", fontsize=7)
    axes[4].grid(alpha=0.3)

    # row 6: gripper signals
    axes[5].step(frame_idx, gripper_raw.astype(np.float32),
                 where="post", color="0.1", lw=1.2, label="gripper_raw")
    if gripper_contact is not None:
        axes[5].step(frame_idx, gripper_contact.astype(np.float32) + 0.05,
                     where="post", color="tab:red", lw=1.2,
                     label="gripper_contact")
    axes[5].set_ylim(-0.2, 1.3)
    axes[5].set_yticks([0, 1])
    axes[5].set_ylabel("gripper")
    axes[5].set_xlabel("frame_idx")
    axes[5].legend(loc="upper right", fontsize=7)
    axes[5].grid(alpha=0.3)

    title = (
        f"{meta.get('session_id', '?')} cam={meta.get('camera_serial', '?')} "
        f"source={meta.get('source', '?')} | T={T}"
    )
    if min_dist is not None:
        finite = min_dist[np.isfinite(min_dist)]
        if finite.size:
            title += f" | min_dist median={float(np.median(finite))*1000:.2f}mm"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    plt.close(fig)

    # ----- Console summary -----
    contact_frames = (delta_pos > 1.0)   # > 1mm displacement
    n_active = int(contact_frames.sum())
    print(f"wrote {args.out}")
    print(f"  T={T}, refine-active frames (Δpos > 1mm): {n_active}")
    if n_active > 0:
        print(f"  |Δposition| (mm) median={float(np.median(delta_pos[contact_frames])):.2f} "
              f"max={float(delta_pos.max()):.2f}")
        print(f"  |δt| (mm) median={float(np.median(dt_mm[contact_frames])):.2f} "
              f"max={float(dt_mm.max()):.2f}")
        print(f"  |δω| (deg) median={float(np.median(dw_deg[contact_frames])):.2f} "
              f"max={float(dw_deg.max()):.2f}")
        print(f"  hoi_loss column means: L_c={float(hoi_loss[:,0].mean()):.5f} "
              f"L_p={float(hoi_loss[:,1].mean()):.5f} "
              f"L_t={float(hoi_loss[:,2].mean()):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
