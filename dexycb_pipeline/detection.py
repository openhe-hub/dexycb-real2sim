"""Detector adapters: 把 per-frame 输入统一成 DetectorOutput.

三条路:
  - from_labels_npz   → Phase 0 (DexYCB GT joint_3d)
  - MediaPipeAndLift  → Phase 1 (MediaPipe Hands + RGBD lifting)
  - HaMeRDetector     → Phase 2 (MP bbox + HaMeR transformer 3D regression)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .loader import Frame


@dataclass
class DetectorOutput:
    L3: np.ndarray          # (21, 3) float64, camera frame meters
    valid: np.ndarray       # (21,) bool, per-keypoint validity
    degraded: bool          # detector-level degradation (no hand / wrong-hand 等)


def from_labels_npz(frame: Frame) -> DetectorOutput:
    """Phase 0: 用 DexYCB GT joint_3d 当 detector 输出.

    DexYCB 在某些帧 (e.g. 序列开头手还没进画面) 用 (-1, -1, -1) 全填
    标记 missing. 在这种帧上 valid=False, 整段 detector 也标 degraded.
    """
    L3 = frame.joint_3d_gt.astype(np.float64)
    per_kpt_valid = np.any(L3 != -1.0, axis=1)
    degraded = not bool(per_kpt_valid.all())
    return DetectorOutput(L3=L3, valid=per_kpt_valid, degraded=degraded)


def lift_uv_to_camera(u: float, v: float, depth_mm: np.ndarray, seg: np.ndarray,
                      K: tuple, hand_label: int = 255,
                      nbhd_radius: int = 2) -> Optional[np.ndarray]:
    """从 (u, v) 像素 + 对齐 depth + intrinsics 反投到 camera frame metric 3D.

    策略: 先在 (2*radius+1)² 邻域取 hand-class 像素的 depth 中值;
    hand-label 像素少于 3 个则退化为"任何非 0 depth";
    全 0 时返回 None.

    Args:
        u, v: float pixel coords (会四舍五入到 int)
        depth_mm: (H, W) uint16 depth in millimeters (DexYCB 标准)
        seg: (H, W) uint8 segmentation, 默认 hand=255
        K: (fx, fy, cx, cy) for color camera (aligned depth 用 color K)
        hand_label: seg 里的 hand class 值

    Returns:
        (3,) np.ndarray camera frame meters, 或 None.
    """
    H, W = depth_mm.shape
    iu, iv = int(round(u)), int(round(v))
    if not (0 <= iu < W and 0 <= iv < H):
        return None

    r = int(nbhd_radius)
    u_lo, u_hi = max(0, iu - r), min(W, iu + r + 1)
    v_lo, v_hi = max(0, iv - r), min(H, iv + r + 1)
    win_d = depth_mm[v_lo:v_hi, u_lo:u_hi].astype(np.float32)
    win_s = seg[v_lo:v_hi, u_lo:u_hi]

    mask = (win_d > 0) & (win_s == hand_label)
    if int(mask.sum()) < 3:
        mask = win_d > 0
    if not bool(mask.any()):
        return None

    z_mm = float(np.median(win_d[mask]))
    z = z_mm * 1e-3

    fx, fy, cx, cy = K
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


class MediaPipeAndLift:
    """Phase 1 入口: 单帧 RGB → MediaPipe → 21 (u,v) → lifting → camera-frame 3D.

    Note on chirality: MediaPipe 的 handedness label 受 image flip 影响,
    DexYCB 是第三视角不翻转, MediaPipe 在它上面对左右标的方向跟 selfie 模式
    可能反过来. 我们不基于 MediaPipe handedness 过滤帧 — 用 detected
    keypoints 的几何照样能跑 mapping; 真要 chirality 过滤就用 frame.mano_side
    (DexYCB GT) + chirality_flip_if_left.
    """

    def __init__(self, hand_label: int = 255, nbhd_radius: int = 2,
                 min_detection_confidence: float = 0.5) -> None:
        import mediapipe as mp   # heavy import → lazy
        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
        )
        self.hand_label = int(hand_label)
        self.nbhd_radius = int(nbhd_radius)

    def __call__(self, frame: Frame) -> DetectorOutput:
        bgr = cv2.imread(str(frame.rgb_path))
        if bgr is None:
            return self._empty(degraded=True)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        res = self._hands.process(rgb)

        if not res.multi_hand_landmarks:
            return self._empty(degraded=True)

        landmarks = res.multi_hand_landmarks[0].landmark
        L3 = np.zeros((21, 3), dtype=np.float64)
        valid = np.zeros(21, dtype=bool)
        for j, lm in enumerate(landmarks):
            u = float(lm.x) * W
            v = float(lm.y) * H
            P = lift_uv_to_camera(
                u, v, frame.depth_mm, frame.seg, frame.K_color,
                hand_label=self.hand_label, nbhd_radius=self.nbhd_radius,
            )
            if P is not None:
                L3[j] = P
                valid[j] = True
        return DetectorOutput(L3=L3, valid=valid, degraded=False)

    def __del__(self):
        try:
            self._hands.close()
        except Exception:
            pass

    @staticmethod
    def _empty(degraded: bool) -> DetectorOutput:
        return DetectorOutput(
            L3=np.zeros((21, 3), dtype=np.float64),
            valid=np.zeros(21, dtype=bool),
            degraded=degraded,
        )


class HaMeRDetector:
    """Phase 2: MP bbox + HaMeR transformer → 21 3D keypoints in DexYCB camera frame.

    Pipeline:
      1. cv2.imread RGB
      2. MediaPipe Hands → 21 (u,v) → 取 min/max 得 hand bbox (xyxy)
      3. HaMeR `ViTDetDataset` 做 crop+resize+normalize (256×256, BBOX_SHAPE 自带)
      4. HaMeR forward → pred_keypoints_3d (canonical hand frame) + pred_cam (s,tx,ty)
      5. `cam_crop_to_full(focal_length=DexYCB_fx)` → cam_t in 实际相机 frame
         (注: 不用 HaMeR 默认 5000 训练 focal, 用 DexYCB 实测 focal 得到正确 metric Z)
      6. 加 principal-point 修正 (HaMeR 假设 cx=W/2, DexYCB 实际 cx≠W/2)
      7. keypoints_camera = pred_keypoints_3d + cam_t_corrected

    左手支持: ViTDetDataset 在 right=0 时水平翻转 image 喂 HaMeR (HaMeR 总当
    "右手" 处理). 输出的 pred_cam 和 pred_keypoints_3d 都在翻转 frame; 翻回
    原图 frame 的方式 (按 demo.py): multiplier = 2*right - 1 (+1 right, -1 left),
    pred_cam[:,1] *= multiplier, 同时 pred_keypoints_3d[:,0] *= multiplier
    (canonical keypoints 也镜像, 让 kp + cam_t 落在原图相机 frame).
    """

    def __init__(self, hamer_root: Path,
                 checkpoint_path: Optional[Path] = None,
                 device: str = "cuda",
                 bbox_rescale: float = 2.5,
                 mp_min_confidence: float = 0.3) -> None:
        # HaMeR 用 ./_DATA 相对 CWD 找 MANO/checkpoint, 这里 patch 成绝对.
        hamer_root = Path(hamer_root).expanduser().resolve()
        import hamer.configs as _hcfg
        _hcfg.CACHE_DIR_HAMER = str(hamer_root / "_DATA")

        from hamer.models import load_hamer, DEFAULT_CHECKPOINT
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        from hamer.utils.renderer import cam_crop_to_full
        import torch as _torch

        ckpt = str(checkpoint_path) if checkpoint_path else \
            str(hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt")
        self.model, self.model_cfg = load_hamer(ckpt)
        self.model = self.model.to(device).eval()
        self.device = device
        self._torch = _torch
        self._ViTDetDataset = ViTDetDataset
        self._cam_crop_to_full = cam_crop_to_full
        self.bbox_rescale = float(bbox_rescale)

        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1,
            min_detection_confidence=float(mp_min_confidence),
        )

    def __del__(self):
        try:
            self._hands.close()
        except Exception:
            pass

    @staticmethod
    def _empty(degraded: bool) -> DetectorOutput:
        return DetectorOutput(
            L3=np.zeros((21, 3), dtype=np.float64),
            valid=np.zeros(21, dtype=bool),
            degraded=degraded,
        )

    def _bbox_from_mp(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """Run MP, return hand bbox xyxy in pixel coords or None."""
        H, W = rgb.shape[:2]
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        xs = np.array([float(p.x) * W for p in lm], dtype=np.float32)
        ys = np.array([float(p.y) * H for p in lm], dtype=np.float32)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)

    def __call__(self, frame: Frame) -> DetectorOutput:
        bgr = cv2.imread(str(frame.rgb_path))
        if bgr is None:
            return self._empty(degraded=True)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        bbox = self._bbox_from_mp(rgb)
        if bbox is None:
            return self._empty(degraded=True)

        right = 1.0 if frame.mano_side == "right" else 0.0

        # ViTDetDataset 处理 crop+normalize+aspect; 它内部 cv2.imread 已是 BGR.
        # right=0 时它会水平翻转 image 让 HaMeR 当 "右手" 跑.
        dataset = self._ViTDetDataset(
            self.model_cfg, bgr,
            np.array([bbox], dtype=np.float32),
            np.array([right], dtype=np.float32),
            rescale_factor=self.bbox_rescale,
        )
        item = dataset[0]

        torch_ = self._torch
        batch = {
            "img":         torch_.from_numpy(item["img"]).unsqueeze(0).to(self.device),
            "box_center":  torch_.from_numpy(item["box_center"]).unsqueeze(0).float().to(self.device),
            "box_size":    torch_.tensor([float(item["box_size"])]).to(self.device),
            "img_size":    torch_.from_numpy(item["img_size"]).unsqueeze(0).float().to(self.device),
            "right":       torch_.tensor([float(item["right"])]).to(self.device),
            "personid":    torch_.tensor([int(item["personid"])]).to(self.device),
        }

        with torch_.no_grad():
            out = self.model(batch)

        # 左/右镜像: HaMeR 看到的是 (可能翻转的) 右手, 输出 cam + keypoints
        # 都在翻转 frame. multiplier = +1 (右) 或 -1 (左), 翻 X 把结果送回原图 frame.
        multiplier = 2.0 * right - 1.0
        pred_cam_mod = out["pred_cam"].clone()
        pred_cam_mod[:, 1] = pred_cam_mod[:, 1] * multiplier

        # 用 DexYCB 实测 focal (而非 HaMeR 训练 focal=5000) 反投, 得到
        # metric 正确的 cam_t in DexYCB 相机 frame.
        fx, fy, cx, cy = frame.K_color
        focal = float((fx + fy) * 0.5)

        cam_t_full = self._cam_crop_to_full(
            pred_cam_mod, batch["box_center"], batch["box_size"],
            batch["img_size"], focal_length=focal,
        )  # (1, 3) 在 "DexYCB-virtual frame" (cx_assumed=W/2, cy_assumed=H/2)

        kp_can = out["pred_keypoints_3d"][0].clone()    # (21, 3) hand-canonical, meters
        kp_can[:, 0] = kp_can[:, 0] * multiplier        # left → mirror canonical X
        kp_cam = (kp_can + cam_t_full[0]).detach().cpu().numpy()  # (21, 3)

        # Principal-point 修正: HaMeR 假设 cx=W/2, DexYCB 实际 cx≠W/2.
        # u_real = focal * X_real/Z + cx_real,  u_HaMeR = focal * X/Z + W/2
        # → X_real = X + (W/2 - cx_real) / focal * Z   (Y 同理)
        H_img, W_img = rgb.shape[:2]
        dx_per_z = (W_img * 0.5 - cx) / focal
        dy_per_z = (H_img * 0.5 - cy) / focal
        kp_cam[:, 0] += dx_per_z * kp_cam[:, 2]
        kp_cam[:, 1] += dy_per_z * kp_cam[:, 2]

        return DetectorOutput(
            L3=kp_cam.astype(np.float64),
            valid=np.ones(21, dtype=bool),
            degraded=False,
        )
