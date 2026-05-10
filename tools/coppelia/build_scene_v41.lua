-- Headless CoppeliaSim V4.1 scene builder for exported RGB-D point clouds.
--
-- Expected command-line named parameters:
--   -Gexport_dir=/abs/path/to/export_dir
--   -Gscene_out=/abs/path/to/output_scene.ttt
--   -Gimporter_path=/abs/path/to/tools/coppelia/import_pointclouds_v41.lua
--   -Gpanda_model_path=/abs/path/to/FrankaEmikaPanda.ttm (optional)
--   -Gadd_franka_panda=0 disables the default Panda import
--   -Gshow_collision_proxies=1 shows fitted collision boxes for debugging

local exportDir = sim.getStringNamedParam("export_dir")
local sceneOut = sim.getStringNamedParam("scene_out")
local importerPath = sim.getStringNamedParam("importer_path")
local pandaModelPath = sim.getStringNamedParam("panda_model_path")
local addFrankaPanda = sim.getStringNamedParam("add_franka_panda")
local showCollisionProxies = sim.getStringNamedParam("show_collision_proxies")

if exportDir == nil or exportDir == "" then
    error("missing -Gexport_dir")
end
if sceneOut == nil or sceneOut == "" then
    error("missing -Gscene_out")
end
if importerPath == nil or importerPath == "" then
    error("missing -Gimporter_path")
end

EXPORT_DIR = exportDir
PANDA_MODEL_PATH = pandaModelPath
ADD_FRANKA_PANDA = addFrankaPanda ~= "0"
SHOW_COLLISION_PROXIES = showCollisionProxies == "1"
dofile(importerPath)

if IMPORTED_HANDLES ~= nil and #IMPORTED_HANDLES > 0 then
    pcall(sim.cameraFitToView, 0, IMPORTED_HANDLES, 1, 1.35)
end

sim.saveScene(sceneOut)
print("saved CoppeliaSim scene: " .. sceneOut)
sim.quitSimulator(true)
