# Simulator Import

This note tracks the current CoppeliaSim bridge for the real RGB-D manipulation
pipeline. The current goal is a metric workcell: put the segmented object point
clouds, simple physics proxies, a fitted tabletop, and a Franka Emika Panda
model into CoppeliaSim at a plausible scale.

There is not yet a robot/camera extrinsic calibration. Until `T_base_camera` is
available, the preferred mode is `table_local`: estimate the table plane from
the RGB-D frame, set that plane to `Z=0`, and place segmented objects above it.

It is not yet a full manipulation-ready scene. The current output now has
first-pass box collision proxies, mass, inertia, friction, restitution, and a
static tabletop collision shape, but it still has no grasp pose, no contact
tuning, and no measured robot-base extrinsic calibration.

## Data Flow

```
rgbd_data.npz + SAM2 seg mask
  -> per-object XYZRGB point clouds
  -> optional table-plane alignment
  -> table-local or camera-visual Coppelia coordinates
  -> fitted per-object collision boxes
  -> obj_*.ply + scene_metadata.{json,lua}
  -> CoppeliaSim point cloud objects + collision proxies + fitted table + Panda model
```

The input RGB-D file is the real capture format:

- `color`: `uint8`, `[H,W,3]`
- `depth_m`: `float32`, `[H,W]`, meters
- `camera_matrix_color`: `float32`, `[3,3]`

The SAM2 mask file must contain `seg` as `[H,W]` or `[T,H,W]`. Pixel value `0`
is background; object ids come from `prompted_obj_ids` when present, otherwise
from unique nonzero mask values.

Current validated input:

```text
/media/openhe/E盘/program/agent/franka/outputs/rgbd_capture_20260504_112056/d435i_925622071356/rgbd_data.npz
outputs/phase3/real_rgbd_d435i/script_run_v2/d435i_sam2_from_boxes.npz
```

## Coordinate Convention

RealSense camera frame:

- `x`: right
- `y`: down
- `z`: forward
- unit: meters

Fallback CoppeliaSim visual frame used by the exporter:

- `X = z_camera`
- `Y = -x_camera`
- `Z = -y_camera`

This makes objects appear in front of the camera along `+X` and roughly above
the table along `+Z`.

For the current real D435I capture, use `--align-table-plane`. That writes a
`table_local` frame:

- `Z=0`: fitted table plane
- `+Z`: above the table
- `X/Y`: axes lying on the fitted table

This is not the same as the Franka robot base frame. Once `T_base_camera` or
`T_world_camera` is calibrated, replace this approximate table-local transform
with the real extrinsic.

The current D435I scene was exported in `table_local` mode. The fitted table
plane had `7241/7986` inliers, ratio `0.907`, which is good enough for visual
alignment.

## Export

Run the exporter from the repo root:

```bash
python tools/coppelia/export_real_rgbd_to_coppelia.py \
    --rgbd-npz /media/openhe/E盘/program/agent/franka/outputs/rgbd_capture_20260504_112056/d435i_925622071356/rgbd_data.npz \
    --sam2-mask outputs/phase3/real_rgbd_d435i/script_run_v2/d435i_sam2_from_boxes.npz \
    --frame-index 0 \
    --out-dir outputs/simulator/d435i_925622071356_sam2 \
    --align-table-plane
```

Useful options:

- `--depth-filter-mm 50`: drop mask points far from the object's median depth.
- `--max-points-per-object 5000`: cap each object for interactive viewing.
- `--point-size 4`: CoppeliaSim point size in pixels.
- `--align-table-plane`: estimate the table from RGB-D and export a local
  tabletop scene with `Z=0` at the table.
- `--collision-density-kg-m3 650`: density used to assign object mass.
- `--collision-padding-m 0.002`: padding added to each fitted collision box.
- `--no-collision-proxy`: export only visual point clouds.

Output structure:

```text
outputs/simulator/d435i_925622071356_sam2/
  d435i_sam2_pointcloud_scene.ttt
  obj_001_yellow_glue_stick.ply
  obj_002_white_robot_arm.ply
  obj_003_wooden_cube_wooden_block.ply
  obj_004_wooden_cube_wooden_block.ply
  scene_metadata.json
  scene_metadata.lua
  import_scene.lua
```

`scene_metadata.json` is for downstream scripts. `scene_metadata.lua` and
`import_scene.lua` are for CoppeliaSim V4.1.

The importer skips objects whose label contains `robot`, so the `white robot
arm` mask is exported for traceability but is not inserted as a manipulation
object.

## CoppeliaSim Import

This machine has a complete CoppeliaSim V4.1 install under:

```text
/media/openhe/Data/coppeliaSim
```

The wrapper at `/media/openhe/E盘/program/robotics/CoppeliaSim/coppeliaSim.sh`
exists, but its binary is missing. Use the `/media/openhe/Data/coppeliaSim`
install for command-line and GUI runs.

The importer avoids Python remote API dependencies. It uses a Lua script inside
CoppeliaSim and the regular API functions `sim.createPointCloud` and
`sim.insertPointsIntoPointCloud`.

It also adds a sparse visible-point proxy because CoppeliaSim V4.1 point-cloud
rendering can be hard to see on this workstation. The proxy uses small
`1.2 mm` spheres sampled from each object point cloud. The original PLY and
native Coppelia point cloud are still present; the proxy is only for viewing.

Steps:

1. Start CoppeliaSim:

   ```bash
   /media/openhe/Data/coppeliaSim/coppeliaSim.sh
   ```

2. Open the generated file:

   ```text
   outputs/simulator/d435i_925622071356_sam2/import_scene.lua
   ```

3. Run that Lua file in CoppeliaSim as an add-on script or paste it into a
   temporary script and execute it.

Expected scene objects:

- `rgbd_capture_camera_frame`: parent dummy at the camera origin.
- `obj_<id>_<id>`: one point cloud per segmented object.
- `obj_<id>_<id>_visible_points`: sparse visual proxy for the point cloud.
- `table_reference_plane`: the single tabletop reference plane. The importer
  removes CoppeliaSim's default `ResizableFloor_5_25` so objects are not trapped
  between two ground planes.
- `franka_panda_table_local`: CoppeliaSim's built-in Franka Emika Panda model.
  Until `T_robotbase_camera` is calibrated, its pose is a temporary table-local
  workcell pose near the fitted table edge, not the measured real robot pose.

Each point cloud is static and intended for inspection only. For each
non-robot object, the importer also creates:

- `obj_<id>_<label>_collision_box`: a dynamic/respondable yaw-only oriented box
  fitted from the object point cloud.

The point cloud remains the visual reference. The collision box is the physical
rigid body that CoppeliaSim uses for contacts. Initial masses are estimated from
box volume with the exporter density setting, so they are plausible defaults,
not measured object weights.

Collision boxes are hidden by default so they do not cover the point-cloud
visualization. To show the blue fitted boxes while debugging, add this to the
headless build command:

```bash
-Gshow_collision_proxies=1
```

The table is imported as one static/respondable `table_reference_plane`. In
`table_local` exports, its top face is placed at `Z=0` so fitted object boxes
start on the tabletop.

The Panda model is loaded from:

```text
/media/openhe/Data/coppeliaSim/models/robots/non-mobile/FrankaEmikaPanda.ttm
```

Current Panda pose is temporary:

```lua
position    = {0.08, -0.34, 0.0}
orientation = {0.0, 0.0, 1.5707963}
```

This pose puts the arm near the fitted table edge and facing the object cluster.
It is not a measured real Franka pose.

## Headless Scene Build

To save a reusable `.ttt` scene without manually opening the GUI:

```bash
QT_QPA_PLATFORM=offscreen /media/openhe/Data/coppeliaSim/coppeliaSim.sh \
    -h \
    -Gexport_dir=/media/openhe/E盘/program/robotics/dexycb/outputs/simulator/d435i_925622071356_sam2 \
    -Gscene_out=/media/openhe/E盘/program/robotics/dexycb/outputs/simulator/d435i_925622071356_sam2/d435i_sam2_pointcloud_scene.ttt \
    -Gimporter_path=/media/openhe/E盘/program/robotics/dexycb/tools/coppelia/import_pointclouds_v41.lua \
    -Gpanda_model_path=/media/openhe/Data/coppeliaSim/models/robots/non-mobile/FrankaEmikaPanda.ttm \
    -c"dofile('/media/openhe/E盘/program/robotics/dexycb/tools/coppelia/build_scene_v41.lua')"
```

The resulting `.ttt` scene contains the imported point-cloud objects and can be
opened later in the CoppeliaSim GUI.

To build a scene without the Panda model, add:

```bash
-Gadd_franka_panda=0
```

To open the latest saved scene in the GUI with the workstation HiDPI settings:

```bash
env \
  DISPLAY=:1 \
  XAUTHORITY=/run/user/1000/gdm/Xauthority \
  QT_X11_NO_MITSHM=1 \
  QT_AUTO_SCREEN_SCALE_FACTOR=1 \
  QT_ENABLE_HIGHDPI_SCALING=1 \
  QT_SCALE_FACTOR=2 \
  QT_SCREEN_SCALE_FACTORS=2 \
  /media/openhe/Data/coppeliaSim/coppeliaSim.sh \
  /media/openhe/E盘/program/robotics/dexycb/outputs/simulator/d435i_925622071356_sam2/d435i_sam2_pointcloud_scene.ttt
```

Use `setsid -f env ...` when launching from an agent shell so the GUI survives
after the shell command returns.

## Current Physics Proxy Check

The current object PLY dimensions are metric and plausible:

- `yellow glue stick`: about `1.7 x 2.7 x 10.3 cm`
- `wooden cube/block 1`: about `2.6 x 4.1 x 3.2 cm`
- `wooden cube/block 2`: about `1.4 x 4.0 x 6.4 cm`

The generated collision boxes are fitted with 1st/99th percentile bounds in
the object-local horizontal PCA frame plus vertical extent. This is deliberately
simple and stable for first contact tests. It is not a high-fidelity mesh.

The Panda model is CoppeliaSim's built-in model and is not scaled. If the ratio
looks wrong in the GUI, first check whether the visible-point proxy is making
small objects look thicker than they are. The real scale lives in the PLY point
coordinates and `scene_metadata.json`.

## Checks

After import:

- In `table_local` mode, segmented objects should sit just above `Z=0`.
- Relative object layout should match the RGB view.
- Point-cloud scale should be metric; a small table object should be centimeters,
  not meters wide.
- If an object appears behind the camera or upside down, first inspect the
  coordinate conversion in `scene_metadata.json`.
- There should be only one tabletop plane: `table_reference_plane`. The importer
  removes the default `ResizableFloor_5_25`.

Common failure modes:

- `seg shape does not match depth shape`: the mask was generated for a different
  resolution or camera stream.
- `no objects exported`: mask ids are background only, or depth is invalid inside
  the mask.
- CoppeliaSim cannot open PLY: run `import_scene.lua` generated by the exporter,
  because it defines the absolute `EXPORT_DIR`.
- Panda appears in an implausible place: expected until `T_base_camera` is
  calibrated; adjust the temporary table-local pose in
  `tools/coppelia/import_pointclouds_v41.lua`.

## Next Steps

To move from visual alignment to manipulation simulation:

- Calibrate or estimate `T_robotbase_camera`.
- Replace the temporary Panda table-local pose with the measured base pose.
- Replace the first-pass fitted boxes with better proxies where needed, such as
  a cylinder/capsule for the glue stick or convex hulls/simplified meshes.
- Measure or tune object mass, friction, and stable initial poses on the fitted
  table.
- Keep the raw point cloud as a visual reference, but use simplified collision
  geometry for physics.
