# IP Demo: Segmented Object Point Clouds in Grasp Frame

This note records the current point-cloud result for the gripper manipulation
demo. The goal is to keep the camera calibration and the temporary grasp/TCP
offset separate.

## Recording

Remote working directory:

```bash
ssh nyu-127
cd ~/zhewen/robo/dexycb_pipeline
source .venv/bin/activate
```

Recording:

```text
outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full
```

Camera:

```text
serial = 925622071356
frames = 180
```

Detected objects:

```text
1: yellow glue stick
2: wooden cube wooden block
```

## Coordinate Chain

The RGB-D object points are first reconstructed in the camera frame from:

```text
depth PNG + SAM2 mask + camera intrinsics
```

The current transform chain is:

```text
P_base  = T_base_camera @ P_camera
P_ee    = inv(T_base_ee) @ T_base_camera @ P_camera
P_grasp = inv(T_ee_grasp) @ P_ee
```

`T_base_camera` maps external D435I camera points into the Franka base frame.
Use the provisional 3.3cm-tag calibration for pipeline testing:

```text
[[-0.0443204970,  0.1476216871, -0.9880503687, 1.1877870404],
 [ 0.9978588566, -0.0410750485, -0.0508973733, 0.1634945834],
 [-0.0480977729, -0.9881906081, -0.1454851413, 0.4333322336],
 [ 0.0,           0.0,           0.0,          1.0]]
```

Calibration note:

```text
provisional 3.3cm-tag T_base_camera
translation residual about 1.02cm
use for visualization / pipeline testing only
```

Do not manually change `T_base_camera` to force the cube to the EE origin. The
camera extrinsic and the gripper/TCP offset are separate problems.

## Temporary Grasp Offset

During the stable grasp segment, the cube center is stable in the recorded EE
frame near:

```text
p_grasp_in_ee = [0.007, -0.319, 0.069] m
```

For now, define a temporary grasp frame with translation only:

```text
T_ee_grasp.translation = [0.007, -0.319, 0.069]
```

No rotation offset is estimated yet.

This makes the cube center land near the grasp-frame origin during the stable
grasp segment while preserving the calibrated camera-to-base transform.

## Outputs

Remote output directory:

```text
outputs/phase3/real_recordings_gd_sam2/
  recording_2026-05-04_12-12-47_full_cam_925622071356/
```

Main point-cloud file:

```text
object_pointclouds_ee.npz
object_pointclouds_ee.summary.json
```

The NPZ contains:

```text
points_camera: (180, 2, 1024, 3)
points_base:   (180, 2, 1024, 3)
points_ee:     (180, 2, 1024, 3)
points_grasp:  (180, 2, 1024, 3)
pcd_valid:     (180, 2, 1024)
pcd_counts:    (180, 2)
T_base_ee:     (180, 4, 4)
T_ee_camera:   (180, 4, 4)
T_ee_grasp:    (4, 4)
T_grasp_camera:(180, 4, 4)
p_grasp_in_ee: (3,)
```

Sampling and filtering:

```text
max_points = 1024 per object per frame
depth_filter_mm = 120
```

Raw mask point counts:

```text
glue stick median: 6517 px
wooden block median: 1633 px
```

Pose interpolation quality:

```text
max camera-frame to robot-pose timestamp delta: 0.0103s
```

Final visualization:

```text
videos_grasp/object_pcd_grasp_h264.mp4
videos_grasp/object_pcd_grasp_preview.jpg
videos_grasp/object_pcd_grasp_video_summary.json
```

The older recorded-EE-frame visualization was removed to avoid confusing it
with the final grasp-frame result.

## Sanity Check

Frame 0 is before grasp:

```text
cube_grasp ~= [0.234, -0.001, 0.174] m
```

So the cube is not at the grasp-frame origin initially, as expected.

Stable grasp segment:

```text
frames 131-152
cube_grasp mean ~= [0.0015, -0.0012, -0.0001] m
cube_grasp std  ~= [0.0058,  0.0047,  0.0028] m
```

This means the cube is within a few millimeters of the temporary grasp origin
during the stable grasp segment.

Interpretation:

```text
Relative motion is consistent with the cube being carried by the gripper.
The earlier 30cm offset was not fixed by changing camera calibration.
It is handled as a temporary EE-to-grasp translation offset.
```

## Reproduction

## Full RGB-D to Grasp-Frame Pipeline on nyu-127

Given an RGB-D recording, the current pipeline on `nyu-127` is:

```text
RGB-D frames
  -> GroundingDINO boxes on one frame
  -> SAM2 video masks
  -> per-object camera-frame point clouds from depth + masks
  -> base-frame point clouds with T_base_camera
  -> recorded-EE-frame point clouds with inv(T_base_ee)
  -> temporary grasp-frame point clouds with inv(T_ee_grasp)
```

Run from:

```bash
ssh nyu-127
cd ~/zhewen/robo/dexycb_pipeline
source .venv/bin/activate
```

### 1. Input RGB-D Recording

For the gripper-manipulation demo:

```text
outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full/
  metadata.json
  poses.csv
  cam_925622071356/
    frames.csv
    color_000000.png ...
    depth_000000.png ...
```

`metadata.json` contains camera intrinsics. `frames.csv` contains camera frame
timestamps. `poses.csv` contains the robot `T_base_ee` time series:

```text
ts, ee_x, ee_y, ee_z, ee_qx, ee_qy, ee_qz, ee_qw, ...
```

Quaternion order is `xyzw`.

### 2. Object Detection and Video Segmentation

Run GroundingDINO + SAM2:

```bash
PYTHONPATH=.:~/zhewen/sam2 python tools/phase3/run_real_recording_gd_sam2.py \
  --recording-dir outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full \
  --camera 925622071356 \
  --sam2-root ~/zhewen/sam2 \
  --out-dir outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356 \
  --prompt "yellow glue stick . wooden cube . wooden block ." \
  --detect-frame 0 \
  --gd-box-threshold 0.18 \
  --gd-text-threshold 0.18 \
  --min-area 400 \
  --max-area 120000
```

Outputs:

```text
outputs/phase3/real_recordings_gd_sam2/
  recording_2026-05-04_12-12-47_full_cam_925622071356/
    grounding_dino_boxes.csv
    grounding_dino_boxes.npz
    recording_2026-05-04_12-12-47_full_cam_925622071356_gd_sam2.npz
    summary.json
```

The GD+SAM2 NPZ stores:

```text
seg: (T, H, W), object mask per frame
object_labels
gd_boxes
gd_scores
camera_info
```

In this demo:

```text
T = 180 frames
object 1 = yellow glue stick
object 2 = wooden cube wooden block
```

### 3. Point Clouds and Coordinate Transforms

Export point clouds:

```bash
PYTHONPATH=. python tools/phase3/export_recording_object_pcd_ee.py \
  --recording-dir outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full \
  --camera 925622071356 \
  --gd-sam2 outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/recording_2026-05-04_12-12-47_full_cam_925622071356_gd_sam2.npz \
  --out outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/object_pointclouds_ee.npz \
  --max-points 1024 \
  --fps-candidate-limit 2048 \
  --depth-filter-mm 120 \
  --p-grasp-in-ee 0.007,-0.319,0.069
```

For each frame and object:

1. SAM2 mask selects object pixels.
2. Depth is lifted to camera-frame XYZ:

```text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = depth_m
```

3. Points are filtered by depth median with `depth_filter_mm = 120`.
4. Up to 1024 points are sampled per object per frame.
5. Points are transformed through:

```text
points_base  = T_base_camera @ points_camera
points_ee    = inv(T_base_ee) @ points_base
points_grasp = inv(T_ee_grasp) @ points_ee
```

`T_base_ee` is interpolated from `poses.csv` at each camera frame timestamp.

Output:

```text
object_pointclouds_ee.npz
object_pointclouds_ee.summary.json
```

Main NPZ arrays:

```text
points_camera: (180, 2, 1024, 3)
points_base:   (180, 2, 1024, 3)
points_ee:     (180, 2, 1024, 3)
points_grasp:  (180, 2, 1024, 3)
pcd_valid:     (180, 2, 1024)
pcd_counts:    (180, 2)
T_base_ee:     (180, 4, 4)
T_ee_camera:   (180, 4, 4)
T_ee_grasp:    (4, 4)
T_grasp_camera:(180, 4, 4)
p_grasp_in_ee: (3,)
```

### 4. Visualization

RGB + bbox + mask + camera-frame point-cloud video:

```bash
PYTHONPATH=. python tools/phase3/make_real_recording_vis_videos.py \
  --recording-dir outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full \
  --camera 925622071356 \
  --gd-sam2 outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/recording_2026-05-04_12-12-47_full_cam_925622071356_gd_sam2.npz \
  --out-dir outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/videos
```

Output:

```text
videos/bbox_mask_pcd_h264.mp4
```

Grasp-frame object point-cloud video:

```bash
PYTHONPATH=. python tools/phase3/make_object_pcd_ee_video.py \
  --pcd-ee outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/object_pointclouds_ee.npz \
  --out-dir outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/videos_grasp \
  --points-key points_grasp \
  --frame-name GRASP \
  --fps 6 \
  --width 900 \
  --height 700
```

Output:

```text
videos_grasp/object_pcd_grasp_h264.mp4
videos_grasp/object_pcd_grasp_preview.jpg
videos_grasp/object_pcd_grasp_video_summary.json
```

### 5. Current Final Result

Final files to use downstream:

```text
outputs/phase3/real_recordings_gd_sam2/
  recording_2026-05-04_12-12-47_full_cam_925622071356/
    object_pointclouds_ee.npz
    object_pointclouds_ee.summary.json
    videos_grasp/object_pcd_grasp_h264.mp4
```

The `points_grasp` field is currently the most useful object-centric frame for
the gripper demo. The cube is near the temporary grasp origin during the stable
grasp interval:

```text
frames 131-152
cube_grasp mean ~= [0.0015, -0.0012, -0.0001] m
cube_grasp std  ~= [0.0058,  0.0047,  0.0028] m
```

This is the expected behavior if the cube is carried by the gripper. The
temporary grasp frame should not be treated as a calibrated Franka TCP yet; it
is a translation-only offset estimated from this demonstration.

Export point clouds:

```bash
PYTHONPATH=. python tools/phase3/export_recording_object_pcd_ee.py \
  --recording-dir outputs/phase3/real_recordings_inputs/recording_2026-05-04_12-12-47_full \
  --camera 925622071356 \
  --gd-sam2 outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/recording_2026-05-04_12-12-47_full_cam_925622071356_gd_sam2.npz \
  --out outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/object_pointclouds_ee.npz \
  --max-points 1024 \
  --fps-candidate-limit 2048 \
  --depth-filter-mm 120 \
  --p-grasp-in-ee 0.007,-0.319,0.069
```

Render grasp-frame video:

```bash
PYTHONPATH=. python tools/phase3/make_object_pcd_ee_video.py \
  --pcd-ee outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/object_pointclouds_ee.npz \
  --out-dir outputs/phase3/real_recordings_gd_sam2/recording_2026-05-04_12-12-47_full_cam_925622071356/videos_grasp \
  --points-key points_grasp \
  --frame-name GRASP \
  --fps 6 \
  --width 900 \
  --height 700
```
