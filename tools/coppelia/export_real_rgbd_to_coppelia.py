"""Export one real RGB-D + SAM2 frame for CoppeliaSim point-cloud viewing.

The exporter keeps the output dependency-light:

* one ASCII PLY per segmented object, with XYZRGB vertices in CoppeliaSim frame
* ``scene_metadata.json`` for Python/downstream consumers
* ``scene_metadata.lua`` for the CoppeliaSim V4.1 Lua importer

Coordinate convention:
    camera frame:    x right, y down, z forward
    Coppelia frame:  X forward, Y left, Z up
    transform:       X=z_cam, Y=-x_cam, Z=-y_cam

If ``--align-table-plane`` is used, the exporter first estimates a dominant
table plane from the full RGB-D frame and writes points in a local table frame:
    X/Y on the fitted table, Z up from the table plane.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_COLORS = np.asarray(
    [
        [230, 40, 40],
        [40, 170, 70],
        [40, 110, 230],
        [220, 135, 30],
        [170, 60, 190],
        [35, 165, 165],
        [150, 120, 40],
        [40, 40, 40],
    ],
    dtype=np.uint8,
)


def sanitize_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "object"


def load_seg(path: Path, frame_index: int) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    data = np.load(path, allow_pickle=True)
    if "seg" not in data:
        raise ValueError(f"{path} does not contain a 'seg' array")
    seg = data["seg"]
    if seg.ndim == 2:
        frame = seg
    elif seg.ndim == 3:
        if frame_index < 0 or frame_index >= seg.shape[0]:
            raise IndexError(
                f"frame-index {frame_index} out of range for seg with {seg.shape[0]} frames"
            )
        frame = seg[frame_index]
    else:
        raise ValueError(f"{path}['seg'] must have shape (H,W) or (T,H,W), got {seg.shape}")

    if "prompted_obj_ids" in data:
        object_ids = data["prompted_obj_ids"].astype(np.int32, copy=False)
    else:
        ids = sorted(set(np.unique(frame).astype(int).tolist()) - {0, 255})
        object_ids = np.asarray(ids, dtype=np.int32)
    labels: dict[int, str] = {}
    if "object_labels" in data:
        raw_labels = [str(x) for x in data["object_labels"].tolist()]
        labels = {
            int(oid): raw_labels[i]
            for i, oid in enumerate(object_ids.tolist())
            if i < len(raw_labels)
        }
    data.close()
    return frame.astype(np.int32, copy=False), object_ids, labels


def load_rgbd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    color = data["color"]
    if "depth_m" in data:
        depth_m = data["depth_m"].astype(np.float32, copy=False)
    elif "depth_raw" in data and "depth_scale" in data:
        depth_m = data["depth_raw"].astype(np.float32) * float(data["depth_scale"])
    else:
        raise ValueError(f"{path} must contain depth_m or depth_raw+depth_scale")
    K = data["camera_matrix_color"].astype(np.float32, copy=False)
    data.close()
    if color.ndim != 3 or color.shape[2] != 3:
        raise ValueError(f"{path}['color'] must have shape (H,W,3), got {color.shape}")
    if depth_m.shape != color.shape[:2]:
        raise ValueError(f"depth shape {depth_m.shape} does not match color shape {color.shape[:2]}")
    return color, depth_m, K


def camera_to_coppelia(points_cam: np.ndarray) -> np.ndarray:
    return np.stack(
        [points_cam[:, 2], -points_cam[:, 0], -points_cam[:, 1]],
        axis=1,
    ).astype(np.float32, copy=False)


def lift_pixels(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, K: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32, copy=False)


def estimate_table_alignment(
    depth_m: np.ndarray,
    K: np.ndarray,
    seg: np.ndarray,
    sample_step: int,
    threshold_m: float,
    iterations: int,
    min_inlier_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    h, w = depth_m.shape
    yy, xx = np.mgrid[0:h:sample_step, 0:w:sample_step]
    ys = yy.reshape(-1)
    xs = xx.reshape(-1)
    z = depth_m[ys, xs].astype(np.float32)

    # Exclude segmented foreground and very far/invalid depth. The lower image
    # half usually contains the tabletop in the current capture setup.
    valid = (
        np.isfinite(z)
        & (z > 0.20)
        & (z < 1.50)
        & (seg[ys, xs] == 0)
        & (ys > int(h * 0.35))
    )
    xs, ys, z = xs[valid], ys[valid], z[valid]
    points = lift_pixels(xs, ys, z, K)
    if len(points) < 100:
        raise RuntimeError(f"not enough background depth points for table fit: {len(points)}")

    rng = np.random.default_rng(20260504)
    best_inliers: np.ndarray | None = None
    best_normal: np.ndarray | None = None
    best_d = 0.0
    for _ in range(iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal = normal / norm
        d = -float(normal @ sample[0])
        dist = np.abs(points @ normal + d)
        inliers = dist < threshold_m
        if best_inliers is None or int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
            best_normal = normal
            best_d = d

    if best_inliers is None or best_normal is None:
        raise RuntimeError("table plane RANSAC failed")
    inlier_count = int(best_inliers.sum())
    inlier_ratio = inlier_count / float(len(points))
    if inlier_ratio < min_inlier_ratio:
        raise RuntimeError(
            f"table plane fit too weak: inliers={inlier_count}/{len(points)} "
            f"({inlier_ratio:.3f})"
        )

    inlier_points = points[best_inliers]
    centroid = inlier_points.mean(axis=0)
    centered = inlier_points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    d = -float(normal @ centroid)

    # Choose the normal direction so segmented object centroids have positive Z.
    object_mask = seg > 0
    obj_ys, obj_xs = np.where(object_mask & np.isfinite(depth_m) & (depth_m > 0))
    if len(obj_xs) > 0:
        obj_z = depth_m[obj_ys, obj_xs].astype(np.float32)
        obj_points = lift_pixels(obj_xs, obj_ys, obj_z, K)
        if float(np.median(obj_points @ normal + d)) < 0:
            normal = -normal
            d = -d

    x_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = x_axis - normal * float(x_axis @ normal)
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = x_axis - normal * float(x_axis @ normal)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    origin = -d * normal
    rotation = np.stack([x_axis, y_axis, normal], axis=0).astype(np.float32)
    origin = origin.astype(np.float32)
    meta = {
        "enabled": True,
        "frame": "table_local",
        "sample_step": int(sample_step),
        "distance_threshold_m": float(threshold_m),
        "candidate_points": int(len(points)),
        "inlier_points": inlier_count,
        "inlier_ratio": float(inlier_ratio),
        "plane_normal_camera": normal.astype(float).tolist(),
        "plane_d_camera": float(d),
        "origin_camera_m": origin.astype(float).tolist(),
        "rotation_camera_to_table": rotation.astype(float).tolist(),
    }
    return rotation, origin, meta


def camera_to_table(points_cam: np.ndarray, rotation: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return ((points_cam - origin[None, :]) @ rotation.T).astype(np.float32, copy=False)


def lift_object(mask: np.ndarray, color: np.ndarray, depth_m: np.ndarray, K: np.ndarray,
                depth_filter_mm: float) -> tuple[np.ndarray, np.ndarray, dict]:
    valid = mask & np.isfinite(depth_m) & (depth_m > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {}

    z_all = depth_m[ys, xs].astype(np.float32)
    if depth_filter_mm > 0:
        z_med = float(np.median(z_all))
        keep = np.abs(z_all - z_med) < depth_filter_mm * 1e-3
        ys, xs, z_all = ys[keep], xs[keep], z_all[keep]
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {}

    points_cam = lift_pixels(xs, ys, z_all, K)
    rgb = color[ys, xs].astype(np.uint8, copy=False)
    bbox = {
        "x1": int(xs.min()),
        "y1": int(ys.min()),
        "x2": int(xs.max() + 1),
        "y2": int(ys.max() + 1),
    }
    return points_cam, rgb, bbox


def deterministic_sample(points: np.ndarray, colors: np.ndarray,
                         max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(points) <= max_points:
        return points, colors
    idx = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    return points[idx], colors[idx]


def fit_collision_box(
    points_sim: np.ndarray,
    default_density_kg_m3: float,
    padding_m: float,
) -> dict:
    """Fit a table-stable yaw-only oriented bounding box for physics."""
    xy = points_sim[:, :2].astype(np.float64, copy=False)
    xy_center = xy.mean(axis=0)
    xy_centered = xy - xy_center[None, :]

    if len(points_sim) >= 3:
        _, _, vh = np.linalg.svd(xy_centered, full_matrices=False)
        axis_x = vh[0]
        if axis_x[0] < 0:
            axis_x = -axis_x
    else:
        axis_x = np.array([1.0, 0.0], dtype=np.float64)
    axis_x = axis_x / max(float(np.linalg.norm(axis_x)), 1e-9)
    axis_y = np.array([-axis_x[1], axis_x[0]], dtype=np.float64)

    projected = np.stack([xy_centered @ axis_x, xy_centered @ axis_y], axis=1)
    lo_xy = np.percentile(projected, 1.0, axis=0)
    hi_xy = np.percentile(projected, 99.0, axis=0)
    center_xy = xy_center + axis_x * ((lo_xy[0] + hi_xy[0]) * 0.5) + axis_y * (
        (lo_xy[1] + hi_xy[1]) * 0.5
    )

    z = points_sim[:, 2].astype(np.float64, copy=False)
    z_lo = float(np.percentile(z, 1.0))
    z_hi = float(np.percentile(z, 99.0))
    z_lo = min(z_lo, 0.0) if z_lo < 0.004 else z_lo

    size_x = max(float(hi_xy[0] - lo_xy[0]) + padding_m * 2.0, 0.008)
    size_y = max(float(hi_xy[1] - lo_xy[1]) + padding_m * 2.0, 0.008)
    size_z = max(float(z_hi - z_lo) + padding_m * 2.0, 0.008)
    center_z = z_lo + size_z * 0.5

    mass_kg = max(default_density_kg_m3 * size_x * size_y * size_z, 0.005)
    yaw_rad = math.atan2(float(axis_x[1]), float(axis_x[0]))
    return {
        "enabled": True,
        "type": "oriented_box",
        "frame": "sim",
        "center_m": [float(center_xy[0]), float(center_xy[1]), float(center_z)],
        "size_m": [float(size_x), float(size_y), float(size_z)],
        "yaw_rad": float(yaw_rad),
        "mass_kg": float(mass_kg),
        "density_kg_m3": float(default_density_kg_m3),
        "friction": 0.75,
        "restitution": 0.05,
        "padding_m": float(padding_m),
        "fit": "xy_pca_z_extent_p1_p99",
    }


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(
                f"{float(p[0]):.7f} {float(p[1]):.7f} {float(p[2]):.7f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def lua_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def lua_number_list(values: Iterable[float | int]) -> str:
    parts = []
    for v in values:
        if isinstance(v, (np.integer, int)):
            parts.append(str(int(v)))
        else:
            fv = float(v)
            parts.append("0" if not math.isfinite(fv) else f"{fv:.7f}")
    return "{" + ", ".join(parts) + "}"


def write_lua_metadata(path: Path, metadata: dict) -> None:
    lines = [
        "-- Generated by tools/coppelia/export_real_rgbd_to_coppelia.py",
        "return {",
        f"  coordinate_frame = {lua_string(metadata['coordinate_frame'])},",
        f"  source_rgbd = {lua_string(metadata['source_rgbd'])},",
        f"  source_sam2_mask = {lua_string(metadata['source_sam2_mask'])},",
        f"  frame_index = {int(metadata['frame_index'])},",
        f"  depth_filter_mm = {float(metadata['depth_filter_mm']):.3f},",
        f"  max_points_per_object = {int(metadata['max_points_per_object'])},",
        "  table_alignment = {",
        f"    enabled = {str(bool(metadata.get('table_alignment', {}).get('enabled', False))).lower()},",
        "  },",
        "  coppelia = {",
        f"    point_size = {float(metadata['coppelia']['point_size']):.3f},",
        f"    max_voxel_size = {float(metadata['coppelia']['max_voxel_size']):.5f},",
        f"    max_points_per_voxel = {int(metadata['coppelia']['max_points_per_voxel'])},",
        "  },",
        "  objects = {",
    ]
    for obj in metadata["objects"]:
        proxy = obj["collision_proxy"]
        if not proxy.get("enabled"):
            proxy = {
                "enabled": False,
                "type": "none",
                "frame": "sim",
                "center_m": [0.0, 0.0, 0.0],
                "size_m": [0.0, 0.0, 0.0],
                "yaw_rad": 0.0,
                "mass_kg": 0.0,
                "density_kg_m3": 0.0,
                "friction": 0.0,
                "restitution": 0.0,
                "padding_m": 0.0,
                "fit": "disabled",
            }
        lines.extend(
            [
                "    {",
                f"      object_id = {int(obj['object_id'])},",
                f"      name = {lua_string(obj['name'])},",
                f"      label = {lua_string(obj['label'])},",
                f"      ply = {lua_string(obj['ply'])},",
                f"      point_count = {int(obj['point_count'])},",
                f"      display_color = {lua_number_list(obj['display_color'])},",
                f"      centroid_camera_m = {lua_number_list(obj['centroid_camera_m'])},",
                f"      centroid_coppelia_m = {lua_number_list(obj['centroid_coppelia_m'])},",
                "      collision_proxy = {",
                f"        enabled = {str(bool(proxy['enabled'])).lower()},",
                f"        type = {lua_string(proxy['type'])},",
                f"        frame = {lua_string(proxy['frame'])},",
                f"        center_m = {lua_number_list(proxy['center_m'])},",
                f"        size_m = {lua_number_list(proxy['size_m'])},",
                f"        yaw_rad = {float(proxy['yaw_rad']):.7f},",
                f"        mass_kg = {float(proxy['mass_kg']):.7f},",
                f"        density_kg_m3 = {float(proxy['density_kg_m3']):.3f},",
                f"        friction = {float(proxy['friction']):.3f},",
                f"        restitution = {float(proxy['restitution']):.3f},",
                f"        padding_m = {float(proxy['padding_m']):.5f},",
                f"        fit = {lua_string(proxy['fit'])},",
                "      },",
                "    },",
            ]
        )
    lines.extend(["  },", "}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_run_script(path: Path, export_dir: Path, importer_path: Path) -> None:
    text = f"""-- Generated CoppeliaSim entrypoint.
-- In CoppeliaSim V4.1: Add > Add-on script, paste/run this file, or run it
-- from a threaded child script. It loads the repo importer below.

EXPORT_DIR = {lua_string(str(export_dir.resolve()))}
dofile({lua_string(str(importer_path.resolve()))})
"""
    path.write_text(text, encoding="utf-8")


def resolve_repo_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / candidate).resolve()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgbd-npz", required=True, help="Path to d435i/d435 rgbd_data.npz")
    ap.add_argument("--sam2-mask", required=True, help="SAM2/GD-SAM2 npz containing seg")
    ap.add_argument("--frame-index", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--depth-filter-mm", type=float, default=50.0)
    ap.add_argument("--max-points-per-object", type=int, default=5000)
    ap.add_argument("--point-size", type=float, default=4.0)
    ap.add_argument("--max-voxel-size", type=float, default=0.005)
    ap.add_argument("--max-points-per-voxel", type=int, default=20)
    ap.add_argument("--collision-density-kg-m3", type=float, default=650.0,
                    help="Density used to assign collision-proxy mass")
    ap.add_argument("--collision-padding-m", type=float, default=0.002,
                    help="Padding added to fitted collision boxes")
    ap.add_argument("--no-collision-proxy", action="store_true",
                    help="Do not write fitted collision-proxy metadata")
    ap.add_argument("--align-table-plane", action="store_true",
                    help="Estimate a table plane from RGB-D and export table-local XYZ")
    ap.add_argument("--table-sample-step", type=int, default=4)
    ap.add_argument("--table-distance-threshold-m", type=float, default=0.008)
    ap.add_argument("--table-ransac-iters", type=int, default=900)
    ap.add_argument("--table-min-inlier-ratio", type=float, default=0.12)
    ap.add_argument("--importer", default="tools/coppelia/import_pointclouds_v41.lua",
                    help="Repo Lua importer path embedded in generated import_scene.lua")
    args = ap.parse_args()

    rgbd_path = Path(args.rgbd_npz).expanduser().resolve()
    mask_path = Path(args.sam2_mask).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    color, depth_m, K = load_rgbd(rgbd_path)
    seg, object_ids, labels = load_seg(mask_path, args.frame_index)
    if seg.shape != depth_m.shape:
        raise ValueError(f"seg shape {seg.shape} does not match depth shape {depth_m.shape}")

    rotation_table = None
    origin_table = None
    table_alignment = {"enabled": False}
    coordinate_frame = "coppelia_visual: X=z_cam, Y=-x_cam, Z=-y_cam, meters"
    if args.align_table_plane:
        rotation_table, origin_table, table_alignment = estimate_table_alignment(
            depth_m=depth_m,
            K=K,
            seg=seg,
            sample_step=max(1, int(args.table_sample_step)),
            threshold_m=float(args.table_distance_threshold_m),
            iterations=int(args.table_ransac_iters),
            min_inlier_ratio=float(args.table_min_inlier_ratio),
        )
        coordinate_frame = "table_local: fitted table plane is Z=0, +Z points above table, meters"

    metadata = {
        "coordinate_frame": coordinate_frame,
        "source_rgbd": str(rgbd_path),
        "source_sam2_mask": str(mask_path),
        "frame_index": int(args.frame_index),
        "depth_filter_mm": float(args.depth_filter_mm),
        "max_points_per_object": int(args.max_points_per_object),
        "table_alignment": table_alignment,
        "coppelia": {
            "point_size": float(args.point_size),
            "max_voxel_size": float(args.max_voxel_size),
            "max_points_per_voxel": int(args.max_points_per_voxel),
        },
        "objects": [],
    }

    for i, oid in enumerate(object_ids.tolist()):
        points_cam, rgb, bbox = lift_object(
            seg == int(oid),
            color,
            depth_m,
            K,
            depth_filter_mm=args.depth_filter_mm,
        )
        if len(points_cam) == 0:
            print(f"skip object_id={oid}: no valid depth points")
            continue
        points_cam, rgb = deterministic_sample(points_cam, rgb, args.max_points_per_object)
        if rotation_table is not None and origin_table is not None:
            points_sim = camera_to_table(points_cam, rotation_table, origin_table)
        else:
            points_sim = camera_to_coppelia(points_cam)
        label = labels.get(int(oid), str(oid))
        name = f"obj_{int(oid):03d}_{sanitize_name(label)}"
        ply_name = f"{name}.ply"
        write_ascii_ply(out_dir / ply_name, points_sim, rgb)

        display = DEFAULT_COLORS[i % len(DEFAULT_COLORS)].astype(int).tolist()
        if args.no_collision_proxy:
            collision_proxy = {"enabled": False}
        else:
            collision_proxy = fit_collision_box(
                points_sim=points_sim,
                default_density_kg_m3=float(args.collision_density_kg_m3),
                padding_m=max(0.0, float(args.collision_padding_m)),
            )
        metadata["objects"].append(
            {
                "object_id": int(oid),
                "name": name,
                "label": label,
                "ply": ply_name,
                "point_count": int(len(points_sim)),
                "bbox_xyxy": bbox,
                "display_color": display,
                "centroid_camera_m": points_cam.mean(axis=0).astype(float).tolist(),
                "centroid_coppelia_m": points_sim.mean(axis=0).astype(float).tolist(),
                "centroid_sim_m": points_sim.mean(axis=0).astype(float).tolist(),
                "collision_proxy": collision_proxy,
            }
        )

    if not metadata["objects"]:
        raise RuntimeError("no objects exported; check mask ids and depth validity")

    (out_dir / "scene_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_lua_metadata(out_dir / "scene_metadata.lua", metadata)
    write_run_script(
        out_dir / "import_scene.lua",
        out_dir,
        resolve_repo_path(args.importer),
    )

    print(f"wrote {out_dir}")
    if table_alignment.get("enabled"):
        print(
            "table fit: "
            f"inliers={table_alignment['inlier_points']}/"
            f"{table_alignment['candidate_points']} "
            f"ratio={table_alignment['inlier_ratio']:.3f}"
        )
    for obj in metadata["objects"]:
        c = obj["centroid_coppelia_m"]
        proxy = obj.get("collision_proxy", {})
        proxy_msg = ""
        if proxy.get("enabled"):
            s = proxy["size_m"]
            proxy_msg = (
                f" collision_box=({s[0] * 100:.1f}, {s[1] * 100:.1f}, "
                f"{s[2] * 100:.1f})cm mass={proxy['mass_kg'] * 1000:.1f}g"
            )
        print(
            f"{obj['name']}: points={obj['point_count']} "
            f"centroid_sim=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})"
            f"{proxy_msg}"
        )


if __name__ == "__main__":
    main()
