"""DexYCB per-frame loader.

不依赖 dex-ycb-toolkit. 原因: toolkit 的 get_dataset() 只支持 s0/s1/s2/s3
split, 没法干净地按 (session, camera) 过滤. 文件结构本身简单, 自己读更直接.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import yaml
from PIL import Image


@dataclass
class Frame:
    frame_idx: int
    t_seconds: float                                # frame_idx / fps
    rgb_path: Path                                  # lazy: caller 自己 cv2.imread
    depth_mm: np.ndarray                            # (480, 640) uint16, mm
    K_color: Tuple[float, float, float, float]     # (fx, fy, cx, cy) for color cam
    joint_3d_gt: np.ndarray                         # (21, 3) float32, camera frame meters
    joint_2d_gt: np.ndarray                         # (21, 2) float32, pixels
    seg: np.ndarray                                 # (480, 640) uint8, hand_label=255
    mano_side: str                                  # "right" | "left"


def _load_session_meta(session_dir: Path) -> dict:
    return yaml.safe_load((session_dir / "meta.yml").read_text())


def _load_intrinsics(dex_ycb_dir: Path, serial: str) -> dict:
    """DexYCB intrinsics yml 含 !!python/tuple, 必须 full_load."""
    p = dex_ycb_dir / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    return yaml.full_load(p.read_text())


def iter_frames(session_dir: Path, serial: str, dex_ycb_dir: Path,
                fps: float = 30.0) -> Iterator[Frame]:
    """遍历一个 (session, camera) 的所有帧.

    用 color intrinsics: aligned_depth_to_color_*.png 已经 warp 到 color
    image plane, 跟 color frame 共用 K.
    """
    meta = _load_session_meta(session_dir)
    intr = _load_intrinsics(dex_ycb_dir, serial)["color"]
    K_color = (float(intr["fx"]), float(intr["fy"]),
               float(intr["ppx"]), float(intr["ppy"]))
    cam_dir = session_dir / serial
    mano_side = meta["mano_sides"][0]

    for frame_idx in range(int(meta["num_frames"])):
        labels = np.load(cam_dir / f"labels_{frame_idx:06d}.npz")
        depth_mm = np.array(
            Image.open(cam_dir / f"aligned_depth_to_color_{frame_idx:06d}.png")
        )
        yield Frame(
            frame_idx=frame_idx,
            t_seconds=frame_idx / fps,
            rgb_path=cam_dir / f"color_{frame_idx:06d}.jpg",
            depth_mm=depth_mm,
            K_color=K_color,
            joint_3d_gt=labels["joint_3d"][0],
            joint_2d_gt=labels["joint_2d"][0],
            seg=labels["seg"],
            mano_side=mano_side,
        )


def session_info(session_dir: Path) -> dict:
    """返回 session 元数据 (不读 per-frame)."""
    return _load_session_meta(session_dir)
