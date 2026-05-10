"""Step 5/6 of HOI plan: 离线 HOI rigid-SE(3) refine 后处理.

读已有主 H5 (含 L3_metric, valid, 等), 可重跑 HaMeR 拿 778 vertex, 或直接
用 H5 里的 21 keypoint 作为 rigid hand points; 再用 SAM2/GD-SAM2 npz、
DexYCB GT seg, 或 DexYCB GT pose+CAD 拿 object contact surface, 跑
hoi.refine_window
per window (T=8, stride=4 默认), 把 refined fields in-place 写回 H5:

    /handpose/position_refined[T,3]   float64
    /handpose/quat_refined_xyzw[T,4]  float64
    /handpose/hoi_delta_se3[T,6]      float32
    /handpose/hoi_loss[T,3]           float32  [L_c, L_p (Step 6+), L_t]
    /handpose/min_hand_obj_dist[T]    float32  (refresh, fingertip-keypoint based)

Step 5 默认 lambda_pen=0 (不需 trimesh + CAD); Step 6 加 --hoi-use-penetration
flag 后启用 L_pen.

不动 detection.py / pipeline.py 主路径; HaMeR forward path 内联自 phase2/
make_mesh_video.py (避免改 detection.py 暴露 mesh).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dexycb_pipeline.contact import min_hand_obj_dist_per_frame
from dexycb_pipeline.hoi import apply_se3, refine_window, se3_exp
from dexycb_pipeline.loader import iter_frames, session_info
from dexycb_pipeline.mapping import (
    chirality_flip_if_left,
    compute_ip_detect_R,
    compute_position,
)
from dexycb_pipeline.object_pcd import build_frame_object_pcd, load_sam2_npz
from dexycb_pipeline.writer import read_h5_as_run, write_h5


def _setup_hamer(hamer_root: Path, ckpt_path: Optional[Path], device: str):
    sys.path.insert(0, str(hamer_root))
    import hamer.configs as _hcfg
    _hcfg.CACHE_DIR_HAMER = str(hamer_root / "_DATA")

    from hamer.models import load_hamer
    if ckpt_path is None:
        ckpt_path = hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
    print(f"loading HaMeR from {ckpt_path}")
    model, model_cfg = load_hamer(str(ckpt_path))
    model = model.to(device).eval()

    import mediapipe as mp
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3
    )
    return model, model_cfg, mp_hands


def _hamer_forward_one_frame(model, model_cfg, mp_hands, bgr,
                             focal: float, mano_side: str,
                             bbox_rescale: float, device: str
                             ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """单帧 forward, 返回 (verts_cam[778,3], kpts_cam[21,3]); 检测失败返回 (None, None)."""
    import cv2
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils.renderer import cam_crop_to_full

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = bgr.shape[:2]
    res = mp_hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None, None
    lm = res.multi_hand_landmarks[0].landmark
    xs = np.array([float(p.x) * W for p in lm], dtype=np.float32)
    ys = np.array([float(p.y) * H for p in lm], dtype=np.float32)
    bbox = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], dtype=np.float32)
    right = 1.0 if mano_side == "right" else 0.0

    dataset = ViTDetDataset(
        model_cfg, bgr, bbox, np.array([right], dtype=np.float32),
        rescale_factor=bbox_rescale,
    )
    item = dataset[0]
    batch = {
        "img":        torch.from_numpy(item["img"]).unsqueeze(0).to(device),
        "box_center": torch.from_numpy(item["box_center"]).unsqueeze(0).float().to(device),
        "box_size":   torch.tensor([float(item["box_size"])]).to(device),
        "img_size":   torch.from_numpy(item["img_size"]).unsqueeze(0).float().to(device),
        "right":      torch.tensor([float(item["right"])]).to(device),
        "personid":   torch.tensor([int(item["personid"])]).to(device),
    }
    with torch.no_grad():
        out = model(batch)

    multiplier = 2.0 * right - 1.0
    pred_cam_mod = out["pred_cam"].clone()
    pred_cam_mod[:, 1] = pred_cam_mod[:, 1] * multiplier
    cam_t_full = cam_crop_to_full(
        pred_cam_mod, batch["box_center"], batch["box_size"],
        batch["img_size"], focal_length=focal,
    )
    cam_t_np = cam_t_full[0].detach().cpu().numpy()

    verts = out["pred_vertices"][0].detach().cpu().numpy()      # (778, 3) canonical
    kpts = out["pred_keypoints_3d"][0].detach().cpu().numpy()   # (21, 3) canonical
    if multiplier < 0:
        verts = verts.copy()
        kpts = kpts.copy()
        verts[:, 0] = -verts[:, 0]
        kpts[:, 0] = -kpts[:, 0]
    verts_cam = (verts + cam_t_np[None, :]).astype(np.float32)
    kpts_cam = (kpts + cam_t_np[None, :]).astype(np.float32)
    return verts_cam, kpts_cam


# DexYCB ycb_id (1-indexed) → models/{folder}/textured_simple.obj.
# 跟 dex-ycb-toolkit `_YCB_CLASSES` 一致 (避免引入 toolkit dep).
_YCB_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}


def _build_obj_meshes_dexycb(session_dir: Path, camera: str, dex_ycb_dir: Path,
                             T: int, meta: dict, grasp_only: bool):
    """Per-frame trimesh.Trimesh, GT pose_y × YCB CAD → camera frame.

    Returns list[Optional[trimesh.Trimesh]] of length T. None 帧 = pose 缺失
    或 CAD 找不到. grasp_only=True → 只 grasp target 一个 mesh per frame
    (跟 contact_mask 用 grasp target seg 一致); False → 多 mesh combine.
    """
    import trimesh
    ycb_ids = list(meta["ycb_ids"])
    grasp_ind = int(meta["ycb_grasp_ind"])
    if grasp_only:
        active_inds = [grasp_ind]
    else:
        active_inds = list(range(len(ycb_ids)))
    cad_cache = {}
    for oi in active_inds:
        ycb_id = int(ycb_ids[oi])
        folder = _YCB_CLASSES.get(ycb_id)
        if folder is None:
            raise SystemExit(f"unknown ycb_id={ycb_id} (not in _YCB_CLASSES)")
        cad_path = dex_ycb_dir / "models" / folder / "textured_simple.obj"
        if not cad_path.exists():
            raise SystemExit(f"YCB CAD not found: {cad_path}")
        cad_cache[oi] = trimesh.load(str(cad_path), force="mesh", process=False)

    cam_dir = session_dir / camera
    obj_meshes: list = [None] * T
    for fi in range(T):
        label_path = cam_dir / f"labels_{fi:06d}.npz"
        if not label_path.exists():
            continue
        label = np.load(label_path)
        poses = label["pose_y"]    # (num_obj, 3, 4) [R | t] obj→camera
        meshes_this_frame = []
        for oi in active_inds:
            P = poses[oi]
            if not np.isfinite(P).all() or np.allclose(P, 0):
                continue
            T4 = np.eye(4, dtype=np.float64)
            T4[:3, :4] = P
            m = cad_cache[oi].copy()
            m.apply_transform(T4)
            meshes_this_frame.append(m)
        if not meshes_this_frame:
            continue
        obj_meshes[fi] = (
            meshes_this_frame[0] if len(meshes_this_frame) == 1
            else trimesh.util.concatenate(meshes_this_frame)
        )
    return obj_meshes


def _build_obj_pcd(session_dir, camera, dex_ycb_dir, T,
                   max_points, depth_filter_mm, fps_candidate_limit,
                   sam2_mask_path, gt_ycb_ids):
    """统一返回 (T, K, P, 3) NaN-padded. sam2_mask_path 给了走 SAM2, 否则 GT seg."""
    if sam2_mask_path is not None:
        sam2_seg, sam2_ids = load_sam2_npz(sam2_mask_path)
        object_ids = sam2_ids
    else:
        sam2_seg = None
        object_ids = np.asarray(gt_ycb_ids, dtype=np.int32)
    pts_l = []
    for fi, frame in enumerate(iter_frames(session_dir, camera, dex_ycb_dir)):
        if fi >= T:
            break
        if sam2_seg is not None:
            seg_frame = sam2_seg[frame.frame_idx]
        else:
            seg_frame = frame.seg
        pts, _v, _c = build_frame_object_pcd(
            frame.depth_mm, seg_frame, object_ids, frame.K_color,
            max_points=max_points,
            depth_filter_mm=depth_filter_mm,
            fps_candidate_limit=fps_candidate_limit,
        )
        pts_l.append(pts)
    return np.stack(pts_l, axis=0)


def _build_obj_surface_pcd_from_meshes(obj_meshes, max_points: int) -> np.ndarray:
    """Convert per-frame posed meshes to deterministic vertex surface pcd.

    Returns (T, 1, max_points, 3) NaN-padded. This avoids the depth/segmentation
    surface bias that can put the contact target several centimeters away from
    the GT CAD surface on DexYCB.
    """
    out = np.full((len(obj_meshes), 1, max_points, 3), np.nan, dtype=np.float32)
    for fi, mesh in enumerate(obj_meshes):
        if mesh is None:
            continue
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        verts = verts[np.isfinite(verts).all(axis=1)]
        if len(verts) == 0:
            continue
        if len(verts) > max_points:
            idx = np.linspace(0, len(verts) - 1, max_points).round().astype(np.int64)
            verts = verts[idx]
        out[fi, 0, :len(verts)] = verts
    return out


def _compute_fingertip_idx(verts_canonical: np.ndarray,
                           kpts_canonical: np.ndarray,
                           fingertip_kpts=(4, 8),
                           k_neighbors: int = 8) -> np.ndarray:
    """每个 fingertip keypoint 取 mesh canonical frame 中最近的 K vertex idx."""
    tree = cKDTree(verts_canonical)
    out = set()
    for kpt_idx in fingertip_kpts:
        _d, idx = tree.query(kpts_canonical[kpt_idx], k=k_neighbors)
        out.update(int(i) for i in np.atleast_1d(idx))
    return np.asarray(sorted(out), dtype=np.int64)


def _refined_kpts_via_se3(kpts_cam: np.ndarray, delta_se3: np.ndarray) -> np.ndarray:
    """Apply per-frame SE(3) δθ to (T, 21, 3) kpts_cam, numpy in/out."""
    omega = torch.tensor(delta_se3[:, :3], dtype=torch.float32)
    t = torch.tensor(delta_se3[:, 3:], dtype=torch.float32)
    R, _ = se3_exp(omega, t)
    V = torch.tensor(kpts_cam, dtype=torch.float32)
    refined = apply_se3(V, R, t).numpy()
    return refined


def _recompute_ee_pose(refined_kpts: np.ndarray, mano_side: str
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """refined L3 重过 mapping → (position[T,3], quat_xyzw[T,4]).

    失败帧 (HaMeR detect 失败导致 NaN, 或 R 退化, 或 R 含 NaN) 保留 identity R
    + NaN position. Rotation.from_matrix 对 NaN 输入会 SVD 失败, 必须先过滤.
    """
    T = refined_kpts.shape[0]
    R_out = np.tile(np.eye(3), (T, 1, 1))
    pos_out = np.full((T, 3), np.nan, dtype=np.float64)
    for ti in range(T):
        L3 = refined_kpts[ti].astype(np.float64)
        if np.isnan(L3).any():
            continue
        R_t, _deg = compute_ip_detect_R(L3)
        if R_t is None or np.isnan(R_t).any():
            continue
        R_t = chirality_flip_if_left(R_t, mano_side)
        R_out[ti] = R_t
        pos_out[ti] = compute_position(L3)
    quat = Rotation.from_matrix(R_out).as_quat()
    return pos_out, quat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, required=True,
                    help="主 H5 (会被 in-place 重写, 加 refined fields)")
    ap.add_argument("--session", required=True,
                    help="SUBJECT/SESSION (under --dex-ycb-dir)")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--dex-ycb-dir", type=Path, required=True)
    ap.add_argument("--hamer-root", type=Path, default=None)
    ap.add_argument("--hamer-ckpt", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bbox-rescale", type=float, default=2.5)
    ap.add_argument("--hand-source", choices=("hamer-verts", "h5-kpts"),
                    default="hamer-verts",
                    help="hamer-verts reruns HaMeR and optimizes a rigid transform "
                         "on 778 vertices. h5-kpts skips HaMeR/GPU and optimizes "
                         "the same rigid transform directly on /handpose/"
                         "landmarks_3d; L_pen is disabled in h5-kpts mode.")
    ap.add_argument("--sam2-mask", type=Path, default=None,
                    help="optional SAM2/GD-SAM2 npz; 不给走 DexYCB GT seg")
    ap.add_argument("--all-objects", action="store_true",
                    help="GT seg 路径默认仅 grasp target; 加此 flag 用全部 ycb_ids")
    ap.add_argument("--depth-filter-mm", type=float, default=50.0)
    ap.add_argument("--max-points", type=int, default=1024)
    ap.add_argument("--fps-candidate-limit", type=int, default=4096)
    ap.add_argument("--contact-pcd-source", choices=("auto", "depth", "mesh"),
                    default="auto",
                    help="L_contact surface source. auto uses DexYCB GT pose+CAD "
                         "mesh vertices when they are already available for "
                         "lambda_pen>0; otherwise it uses depth/seg pcd. mesh "
                         "requires DexYCB GT pose+CAD and no --sam2-mask.")
    ap.add_argument("--thr-close", type=float, default=0.008)
    ap.add_argument("--thr-refine-min", type=float, default=0.0,
                    help="optional lower gate for refine-active frames. Frames "
                         "with fingertip min_dist <= this value are already close "
                         "enough and are excluded from L_contact, preventing "
                         "temporal smoothing from moving good contacts.")
    ap.add_argument("--thr-open", type=float, default=0.015,
                    help="contact 帧定义阈值 (m): fingertip min_dist < 此值则进 L_contact")
    ap.add_argument("--lambda-contact", type=float, default=1.0)
    ap.add_argument("--lambda-pen", type=float, default=0.0,
                    help="L_pen 权重 (Step 6). > 0 + 不传 --sam2-mask 时启用 "
                         "DexYCB GT pose+CAD 路径. 默认 0 (Step 5 行为).")
    ap.add_argument("--lambda-temp", type=float, default=0.1)
    ap.add_argument("--zero-noncontact-delta", action="store_true",
                    help="after overlapping-window averaging, force δθ=0 on "
                         "frames outside contact_mask. Useful for selective "
                         "refine so temporal smoothing cannot move frames that "
                         "failed the trigger.")
    ap.add_argument("--lbfgs-steps", type=int, default=20)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--fingertip-k-neighbors", type=int, default=1,
                    help="每个 fingertip keypoint 取 mesh K 个最近 vertex 算 L_contact. "
                         "K 太大会引入指尖背面 vertex, mean 把整手拉过 obj 表面 "
                         "(实测 K=8 推手 60mm); 默认 K=1 (即 2 vertex 总, 跟 keypoint "
                         "几何一致).")
    ap.add_argument("--opt-kpts", type=int, nargs="+", default=[4],
                    help="refine_window V_init 用的 keypoint idx, contact_mask 也"
                         "用同样 keypoint 的 min dist 决定. SE(3) rigid 下无法同时"
                         "让多 fingertip 接触不同位置, 默认只 thumb_tip(4); 传 "
                         "[4,8] 等价于 mean over thumb+index, 在 index 不接触时把"
                         "整手推过 obj.")
    args = ap.parse_args()

    # ----- 1. Load H5 -----
    print(f"[refine_hoi] reading {args.h5}")
    run = read_h5_as_run(args.h5.expanduser().resolve())
    T = len(run.frame_idx)
    print(f"  T={T}  valid={int(run.valid.sum())}  source={run.source}  side={run.mano_side}")

    # ----- 2. Hand points per frame -----
    import cv2
    dex_ycb_dir = args.dex_ycb_dir.expanduser().resolve()
    session_dir = (dex_ycb_dir / args.session).resolve()
    fx, fy, _cx, _cy = run.K_color
    focal = (fx + fy) / 2.0

    if args.hand_source == "hamer-verts":
        if args.hamer_root is None:
            raise SystemExit("--hamer-root is required when --hand-source hamer-verts")
        model, model_cfg, mp_hands = _setup_hamer(
            args.hamer_root.expanduser().resolve(), args.hamer_ckpt, args.device,
        )

        verts_cam = np.full((T, 778, 3), np.nan, dtype=np.float32)
        kpts_cam = np.full((T, 21, 3), np.nan, dtype=np.float32)
        fingertip_idx = None

        for fi, frame in enumerate(iter_frames(session_dir, args.camera, dex_ycb_dir)):
            if fi >= T:
                break
            bgr = cv2.imread(str(frame.rgb_path))
            if bgr is None:
                continue
            v, k = _hamer_forward_one_frame(
                model, model_cfg, mp_hands, bgr, focal, frame.mano_side,
                args.bbox_rescale, args.device,
            )
            if v is None:
                continue
            verts_cam[fi] = v
            kpts_cam[fi] = k
            # fingertip_idx 不再被 refine_window 用 (V_init 已经是 keypoint subset);
            # 留 print 仅作信息: 选 opt_kpts 周围 K vertex 当未来 mesh 路径占位.
            if fingertip_idx is None:
                fingertip_idx = _compute_fingertip_idx(
                    v, k, fingertip_kpts=tuple(args.opt_kpts),
                    k_neighbors=args.fingertip_k_neighbors,
                )
                print(f"  fingertip vertex subset (info only): {len(fingertip_idx)} "
                      f"verts (kpts={args.opt_kpts}, K={args.fingertip_k_neighbors})")
            if fi % 20 == 0:
                print(f"  HaMeR forward frame {fi}/{T}", flush=True)
        mp_hands.close()

        detect_ok = ~np.isnan(verts_cam[:, 0, 0])
        print(f"  HaMeR detect ok: {int(detect_ok.sum())}/{T}")
        if int(detect_ok.sum()) < 2:
            raise SystemExit("too few HaMeR detections; abort")
    else:
        kpts_cam = run.L3_metric.astype(np.float32).copy()
        kpts_cam[~run.L3_valid] = np.nan
        verts_cam = kpts_cam
        detect_ok = np.isfinite(kpts_cam[:, :, 0]).any(axis=1)
        print(f"  H5 keypoint frames with any valid keypoint: {int(detect_ok.sum())}/{T}")
        if args.lambda_pen > 0:
            print("  [skip] L_pen needs 778 hand vertices; h5-kpts mode disables L_pen")

    # ----- 3. Build object contact surface -----
    if args.sam2_mask is not None:
        sam2_path = args.sam2_mask.expanduser().resolve()
        meta = None
        gt_ycb_ids = None
    else:
        sam2_path = None
        meta = session_info(session_dir)
        if args.all_objects:
            gt_ycb_ids = list(meta["ycb_ids"])
        else:
            gt_ycb_ids = [meta["ycb_ids"][meta["ycb_grasp_ind"]]]

    need_meshes = (
        sam2_path is None and (
            (args.lambda_pen > 0 and args.hand_source == "hamer-verts")
            or args.contact_pcd_source == "mesh"
            or (args.contact_pcd_source == "auto"
                and args.lambda_pen > 0
                and args.hand_source == "hamer-verts")
        )
    )
    obj_meshes = None
    if need_meshes:
        obj_meshes = _build_obj_meshes_dexycb(
            session_dir, args.camera, dex_ycb_dir, T,
            meta=meta,
            grasp_only=not args.all_objects,
        )
        n_mesh_ok = sum(1 for m in obj_meshes if m is not None)
        print(f"  obj_meshes built: {n_mesh_ok}/{T} frames")

    use_mesh_contact = (
        obj_meshes is not None
        and (
            args.contact_pcd_source == "mesh"
            or (args.contact_pcd_source == "auto"
                and args.lambda_pen > 0
                and args.hand_source == "hamer-verts")
        )
    )
    if args.contact_pcd_source == "mesh" and obj_meshes is None:
        raise SystemExit("--contact-pcd-source mesh requires DexYCB GT pose+CAD "
                         "(no --sam2-mask)")

    if use_mesh_contact:
        obj_pcd = _build_obj_surface_pcd_from_meshes(obj_meshes, args.max_points)
        obj_pcd_source = "gt-pose-cad mesh vertices"
    else:
        obj_pcd = _build_obj_pcd(
            session_dir, args.camera, dex_ycb_dir, T,
            args.max_points, args.depth_filter_mm, args.fps_candidate_limit,
            sam2_path, gt_ycb_ids,
        )
        obj_pcd_source = "sam2" if sam2_path else f"gt-seg depth ycb_ids={gt_ycb_ids}"
    print(f"  obj_pcd shape={obj_pcd.shape} source={obj_pcd_source}")

    # ----- 4. Fingertip-keypoint min_dist + contact mask -----
    # contact_mask 跟 opt 用同 opt_kpts (语义统一: opt 哪些帧 ↔ opt loss 哪些 kpt).
    opt_kpts = list(args.opt_kpts)
    kpt_for_dist = kpts_cam[:, opt_kpts, :]
    min_dist_pre = min_hand_obj_dist_per_frame(kpt_for_dist, obj_pcd)
    contact_mask = (
        run.valid
        & detect_ok
        & ~np.isnan(min_dist_pre)
        & (min_dist_pre > args.thr_refine_min)
        & (min_dist_pre < args.thr_open)
    )
    n_contact = int(contact_mask.sum())
    print(f"  contact frames ({args.thr_refine_min*1000:.1f}mm < min_dist "
          f"< {args.thr_open*1000:.1f}mm): {n_contact}/{T}")

    # ----- 4b. L_pen mesh availability (Step 6, GT pose+CAD) -----
    if args.lambda_pen > 0:
        if args.hand_source != "hamer-verts":
            pass
        elif args.sam2_mask is not None:
            print("  [skip] L_pen needs DexYCB GT pose + YCB CAD; "
                  "running with SAM2 npz, no pose ⇒ disable L_pen")

    # ----- 5. Window-batched opt -----
    # V_init = full 778 vertex (camera frame). L_contact 内部用 fingertip_idx
    # 选每个 opt_kpt 最近 1 vertex (KDTree on canonical mesh, 跟 keypoint 等价).
    # L_pen (Step 6) 用全 778 vertex 防止整手穿过 obj.
    delta_full = np.zeros((T, 6), dtype=np.float32)
    delta_count = np.zeros(T, dtype=np.int32)
    loss_c = np.zeros(T, dtype=np.float32)
    loss_p_per = np.zeros(T, dtype=np.float32)
    loss_t_per = np.zeros(T, dtype=np.float32)

    if n_contact > 0:
        # Replace NaN hand points (detect failure frames) with 0; contact_mask filtered.
        verts_safe = np.nan_to_num(verts_cam, nan=0.0)
        if args.hand_source == "hamer-verts":
            # fingertip_idx for L_contact subset: 取 opt_kpts 在 mesh 中各最近 1 vertex
            ft_idx_for_loss = _compute_fingertip_idx(
                verts_safe[int(np.where(detect_ok)[0][0])],
                kpts_cam[int(np.where(detect_ok)[0][0])],
                fingertip_kpts=tuple(opt_kpts),
                k_neighbors=1,
            )
        else:
            ft_idx_for_loss = np.asarray(opt_kpts, dtype=np.int64)
        for w_start in range(0, T, args.stride):
            w_end = min(w_start + args.window, T)
            if w_end - w_start < 2:
                break
            if not contact_mask[w_start:w_end].any():
                continue
            obj_meshes_window = (
                obj_meshes[w_start:w_end] if obj_meshes is not None else None
            )
            res = refine_window(
                verts_safe[w_start:w_end],
                obj_pcd[w_start:w_end],
                contact_mask[w_start:w_end],
                thr_close=args.thr_close,
                lambda_contact=args.lambda_contact,
                lambda_pen=args.lambda_pen if args.hand_source == "hamer-verts" else 0.0,
                lambda_temp=args.lambda_temp,
                lbfgs_steps=args.lbfgs_steps,
                device=args.device,
                fingertip_idx=ft_idx_for_loss,
                obj_meshes=(
                    obj_meshes_window if args.hand_source == "hamer-verts" else None
                ),
            )
            delta_full[w_start:w_end] += res.delta_se3
            delta_count[w_start:w_end] += 1
            loss_c[w_start:w_end] += res.loss_contact
            loss_p_per[w_start:w_end] += float(res.loss_pen)
            loss_t_per[w_start:w_end] += float(res.loss_temp)
            if not res.converged:
                print(f"  WARN: window [{w_start},{w_end}) did not converge "
                      f"(final_loss={res.final_loss})")
        # Average overlapping windows
        cnt = np.maximum(delta_count, 1)[:, None]
        delta_full = delta_full / cnt
        loss_c = loss_c / np.maximum(delta_count, 1)
        loss_p_per = loss_p_per / np.maximum(delta_count, 1)
        loss_t_per = loss_t_per / np.maximum(delta_count, 1)
        if args.zero_noncontact_delta:
            delta_full[~contact_mask] = 0.0
            loss_t_per[~contact_mask] = 0.0

    # ----- 6. Apply δθ to keypoints, recompute EE pose -----
    refined_kpts = _refined_kpts_via_se3(kpts_cam, delta_full)
    refined_position, refined_quat = _recompute_ee_pose(refined_kpts, run.mano_side)

    # Post-refine min_dist for diagnostic (用同 opt_kpts 跟 pre 对比)
    refined_kpt_for_dist = refined_kpts[:, opt_kpts, :]
    min_dist_post = min_hand_obj_dist_per_frame(refined_kpt_for_dist, obj_pcd)

    # ----- 7. Update RunOutputs and rewrite H5 -----
    run.position_refined = refined_position
    run.quat_refined_xyzw = refined_quat
    run.hoi_delta_se3 = delta_full
    hoi_loss = np.zeros((T, 3), dtype=np.float32)
    hoi_loss[:, 0] = loss_c
    hoi_loss[:, 1] = loss_p_per
    hoi_loss[:, 2] = loss_t_per
    run.hoi_loss = hoi_loss
    run.min_hand_obj_dist = min_dist_post.astype(np.float32)

    write_h5(args.h5.expanduser().resolve(), run)
    print(f"[done] in-place rewrote {args.h5}")

    # ----- Diagnostic summary -----
    if n_contact > 0:
        c_mask = contact_mask
        med_pre = float(np.nanmedian(min_dist_pre[c_mask])) * 1000.0
        med_post = float(np.nanmedian(min_dist_post[c_mask])) * 1000.0
        print(f"  contact-frame min_dist median (mm):  pre={med_pre:.2f}  post={med_post:.2f}  Δ={med_post-med_pre:+.2f}")
        delta_norm = np.linalg.norm(delta_full[c_mask, 3:], axis=-1) * 1000.0
        if delta_norm.size:
            print(f"  |δt| (mm) on contact frames: mean={delta_norm.mean():.2f} max={delta_norm.max():.2f}")
        # Penetration vertex count pre/post (Step 6 diagnostic)
        if obj_meshes is not None and args.hand_source == "hamer-verts":
            refined_verts = _refined_kpts_via_se3(verts_cam, delta_full)
            pen_pre, pen_post = 0, 0
            for ti in range(T):
                if not c_mask[ti] or obj_meshes[ti] is None:
                    continue
                m = obj_meshes[ti]
                vp = verts_cam[ti]
                vr = refined_verts[ti]
                if np.isnan(vp).any():
                    continue
                try:
                    sd_pre = m.proximity.signed_distance(vp.astype(np.float64))
                    sd_post = m.proximity.signed_distance(vr.astype(np.float64))
                except Exception:
                    continue
                pen_pre += int((sd_pre < 0).sum())
                pen_post += int((sd_post < 0).sum())
            if pen_pre > 0:
                pct = (pen_pre - pen_post) / pen_pre * 100.0
                print(f"  inside-mesh hand vertex count (sum over contact frames): "
                      f"pre={pen_pre}  post={pen_post}  Δ={pen_post-pen_pre:+d} ({pct:+.1f}%)")
            else:
                print(f"  inside-mesh hand vertex count: pre=0 post={pen_post} (no penetration to start)")
    else:
        print("  no contact frames; refined fields = identity / 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
