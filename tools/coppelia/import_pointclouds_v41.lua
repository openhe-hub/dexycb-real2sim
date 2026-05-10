-- Import RGB-D object point clouds into CoppeliaSim V4.1.
--
-- Usage:
--   1. Run tools/coppelia/export_real_rgbd_to_coppelia.py.
--   2. Open the generated import_scene.lua in CoppeliaSim and execute it.
--
-- The generated import_scene.lua defines EXPORT_DIR and dofile()'s this file.

local function joinPath(a, b)
    if string.sub(a, -1) == "/" then
        return a .. b
    end
    return a .. "/" .. b
end

local function readAsciiPly(path)
    local f = assert(io.open(path, "r"), "cannot open PLY: " .. path)
    local vertexCount = nil
    while true do
        local line = f:read("*line")
        if line == nil then
            error("PLY ended before end_header: " .. path)
        end
        local n = string.match(line, "^element%s+vertex%s+(%d+)")
        if n ~= nil then
            vertexCount = tonumber(n)
        end
        if line == "end_header" then
            break
        end
    end
    if vertexCount == nil then
        error("PLY missing element vertex: " .. path)
    end

    local points = {}
    local colors = {}
    for _ = 1, vertexCount do
        local line = f:read("*line")
        if line == nil then
            break
        end
        local x, y, z, r, g, b = string.match(
            line,
            "^%s*([%-%d%.eE]+)%s+([%-%d%.eE]+)%s+([%-%d%.eE]+)%s+(%d+)%s+(%d+)%s+(%d+)"
        )
        if x ~= nil then
            points[#points + 1] = tonumber(x)
            points[#points + 1] = tonumber(y)
            points[#points + 1] = tonumber(z)
            colors[#colors + 1] = tonumber(r)
            colors[#colors + 1] = tonumber(g)
            colors[#colors + 1] = tonumber(b)
        end
    end
    f:close()
    return points, colors
end

local function safeSetName(handle, name)
    local ok = pcall(sim.setObjectName, handle, name)
    if not ok then
        sim.setObjectName(handle, name .. "_" .. tostring(handle))
    end
end

local function pointBounds(points)
    local mn = {math.huge, math.huge, math.huge}
    local mx = {-math.huge, -math.huge, -math.huge}
    for i = 1, #points, 3 do
        local x, y, z = points[i], points[i + 1], points[i + 2]
        if x < mn[1] then mn[1] = x end
        if y < mn[2] then mn[2] = y end
        if z < mn[3] then mn[3] = z end
        if x > mx[1] then mx[1] = x end
        if y > mx[2] then mx[2] = y end
        if z > mx[3] then mx[3] = z end
    end
    return mn, mx
end

local function shouldSkipObject(obj)
    local label = string.lower(obj.label or obj.name or "")
    return string.find(label, "robot", 1, true) ~= nil
end

local function removeObjectByName(name)
    local ok, handle = pcall(sim.getObjectHandle, name)
    if ok and handle ~= nil and handle >= 0 then
        local removed = pcall(sim.removeModel, handle)
        if not removed then
            pcall(sim.removeObject, handle)
        end
        print("removed default scene object: " .. name)
    end
end

local function extendBounds(bounds, mn, mx)
    if bounds.min == nil then
        bounds.min = {mn[1], mn[2], mn[3]}
        bounds.max = {mx[1], mx[2], mx[3]}
        return
    end
    for i = 1, 3 do
        if mn[i] < bounds.min[i] then bounds.min[i] = mn[i] end
        if mx[i] > bounds.max[i] then bounds.max[i] = mx[i] end
    end
end

local function setDynamicsFlags(shape, static, respondable)
    if static then
        sim.setObjectInt32Parameter(shape, sim.shapeintparam_static, 1)
    else
        sim.setObjectInt32Parameter(shape, sim.shapeintparam_static, 0)
    end
    if respondable then
        sim.setObjectInt32Parameter(shape, sim.shapeintparam_respondable, 1)
    else
        sim.setObjectInt32Parameter(shape, sim.shapeintparam_respondable, 0)
    end
end

local function setCuboidMassAndInertia(shape, size, mass)
    local sx, sy, sz = size[1], size[2], size[3]
    local inertia = {
        (sy * sy + sz * sz) * mass / 12.0, 0, 0,
        0, (sx * sx + sz * sz) * mass / 12.0, 0,
        0, 0, (sx * sx + sy * sy) * mass / 12.0,
    }
    local transform = sim.getObjectMatrix(shape, -1)
    sim.setShapeMassAndInertia(shape, mass, inertia, {0, 0, 0}, transform)
end

local function setEngineMaterial(shape, friction, restitution)
    if sim.bullet_body_friction ~= nil then
        pcall(sim.setEngineFloatParameter, sim.bullet_body_friction, shape, friction)
    end
    if sim.bullet_body_restitution ~= nil then
        pcall(sim.setEngineFloatParameter, sim.bullet_body_restitution, shape, restitution)
    end
    if sim.ode_body_friction ~= nil then
        pcall(sim.setEngineFloatParameter, sim.ode_body_friction, shape, friction)
    end
    if sim.newton_body_staticfriction ~= nil then
        pcall(sim.setEngineFloatParameter, sim.newton_body_staticfriction, shape, friction)
    end
    if sim.newton_body_kineticfriction ~= nil then
        pcall(sim.setEngineFloatParameter, sim.newton_body_kineticfriction, shape, friction)
    end
    if sim.newton_body_restitution ~= nil then
        pcall(sim.setEngineFloatParameter, sim.newton_body_restitution, shape, restitution)
    end
end

local function makeRenderableCollidable(shape)
    local props = sim.objectspecialproperty_collidable
        + sim.objectspecialproperty_measurable
        + sim.objectspecialproperty_detectable_all
        + sim.objectspecialproperty_renderable
    sim.setObjectSpecialProperty(shape, props)
end

local function addTableReference(bounds, parent, tableAligned)
    if bounds.min == nil then
        return
    end
    local pad = 0.08
    local sx = math.max((bounds.max[1] - bounds.min[1]) + pad * 2.0, 0.45)
    local sy = math.max((bounds.max[2] - bounds.min[2]) + pad * 2.0, 0.35)
    local sz = 0.006
    local cx = (bounds.min[1] + bounds.max[1]) * 0.5
    local cy = (bounds.min[2] + bounds.max[2]) * 0.5
    local cz = bounds.min[3] - sz * 0.5 - 0.002
    if tableAligned then
        cz = -sz * 0.5
    end

    local tableTop = sim.createPureShape(0, 16, {sx, sy, sz}, 0)
    safeSetName(tableTop, "table_reference_plane")
    sim.setObjectPosition(tableTop, -1, {cx, cy, cz})
    sim.setObjectParent(tableTop, parent, true)
    setDynamicsFlags(tableTop, true, true)
    makeRenderableCollidable(tableTop)
    setEngineMaterial(tableTop, 0.85, 0.02)
    sim.setShapeColor(tableTop, "", sim.colorcomponent_ambient_diffuse, {0.62, 0.62, 0.62})
    IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = tableTop
    print(string.format("added table_reference_plane: center=(%.3f, %.3f, %.3f), size=(%.3f, %.3f, %.3f)", cx, cy, cz, sx, sy, sz))
end

local function addFrankaPanda()
    local modelPath = PANDA_MODEL_PATH
    if modelPath == nil or modelPath == "" then
        modelPath = "/media/openhe/Data/coppeliaSim/models/robots/non-mobile/FrankaEmikaPanda.ttm"
    end

    local f = io.open(modelPath, "r")
    if f == nil then
        print("FrankaEmikaPanda model not found: " .. modelPath)
        return
    end
    f:close()

    local ok, handle = pcall(sim.loadModel, modelPath)
    if not ok or handle == nil or handle < 0 then
        print("failed to load FrankaEmikaPanda model: " .. modelPath)
        return
    end
    safeSetName(handle, "franka_panda_table_local")
    -- Temporary table-local pose until the real T_robotbase_camera is known.
    -- The objects are around X=0.4..0.5m, so this places the base at the
    -- table edge with the arm facing the captured workspace.
    sim.setObjectPosition(handle, -1, {0.08, -0.34, 0.0})
    sim.setObjectOrientation(handle, -1, {0.0, 0.0, 1.5707963})
    IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = handle
    print("loaded FrankaEmikaPanda model: " .. modelPath)
end

local function addVisiblePointProxy(obj, points, parent)
    local color = obj.display_color or {200, 80, 80}
    local rgb = {color[1] / 255.0, color[2] / 255.0, color[3] / 255.0}
    local pointCount = math.floor(#points / 3)
    local maxMarkers = math.min(pointCount, 450)
    if maxMarkers <= 0 then
        return
    end

    local proxyParent = sim.createDummy(0.004)
    safeSetName(proxyParent, obj.name .. "_visible_points")
    sim.setObjectParent(proxyParent, parent, true)
    IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = proxyParent

    local stride = math.max(1, math.floor(pointCount / maxMarkers))
    local made = 0
    for pointIndex = 1, pointCount, stride do
        local base = (pointIndex - 1) * 3 + 1
        local marker = sim.createPureShape(1, 8, {0.0012, 0.0012, 0.0012}, 0)
        sim.setObjectPosition(marker, -1, {points[base], points[base + 1], points[base + 2]})
        sim.setObjectParent(marker, proxyParent, true)
        sim.setShapeColor(marker, "", sim.colorcomponent_ambient_diffuse, rgb)
        IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = marker
        made = made + 1
        if made >= maxMarkers then
            break
        end
    end
    print(string.format("visible proxy %s: %d markers", obj.name, made))
end

local function addCollisionProxy(obj, parent)
    local proxy = obj.collision_proxy
    if proxy == nil or proxy.enabled ~= true or proxy.type ~= "oriented_box" then
        return
    end
    local size = proxy.size_m
    local center = proxy.center_m
    if size == nil or center == nil then
        return
    end

    local mass = math.max(proxy.mass_kg or 0.02, 0.005)
    local box = sim.createPureShape(0, 16, size, mass)
    safeSetName(box, obj.name .. "_collision_box")
    sim.setObjectPosition(box, -1, center)
    sim.setObjectOrientation(box, -1, {0.0, 0.0, proxy.yaw_rad or 0.0})
    sim.setObjectParent(box, parent, true)
    setCuboidMassAndInertia(box, size, mass)
    setDynamicsFlags(box, false, true)
    makeRenderableCollidable(box)
    setEngineMaterial(box, proxy.friction or 0.75, proxy.restitution or 0.05)
    sim.setShapeColor(box, "", sim.colorcomponent_ambient_diffuse, {0.20, 0.55, 0.90})
    if SHOW_COLLISION_PROXIES ~= true then
        sim.setObjectInt32Parameter(box, sim.objintparam_visibility_layer, 0)
    end
    IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = box
    print(string.format(
        "collision proxy %s: box size=(%.3f, %.3f, %.3f), mass=%.3f kg",
        obj.name, size[1], size[2], size[3], mass
    ))
end

local exportDir = EXPORT_DIR
if exportDir == nil then
    error("EXPORT_DIR is not defined. Run the generated import_scene.lua.")
end

local metadata = assert(loadfile(joinPath(exportDir, "scene_metadata.lua")))()
removeObjectByName("ResizableFloor_5_25")

local parent = sim.createDummy(0.03)
safeSetName(parent, "rgbd_capture_camera_frame")

local maxVoxelSize = metadata.coppelia.max_voxel_size or 0.005
local maxPtsPerVoxel = metadata.coppelia.max_points_per_voxel or 20
local pointSize = math.max(metadata.coppelia.point_size or 4, 10)

IMPORTED_HANDLES = {}
local objectBounds = {}

for _, obj in ipairs(metadata.objects) do
    if shouldSkipObject(obj) then
        print(string.format("skipped %s: robot/not manipulation object", obj.name))
    else
        local plyPath = joinPath(exportDir, obj.ply)
        local points, colors = readAsciiPly(plyPath)
        local mn, mx = pointBounds(points)
        extendBounds(objectBounds, mn, mx)
        local cloud = sim.createPointCloud(maxVoxelSize, maxPtsPerVoxel, 8, pointSize)
        safeSetName(cloud, obj.name)
        sim.setObjectParent(cloud, parent, true)
        addVisiblePointProxy(obj, points, parent)
        addCollisionProxy(obj, parent)
        IMPORTED_HANDLES[#IMPORTED_HANDLES + 1] = cloud

        -- bit0: points are relative to the point-cloud reference frame.
        -- bit1: colors contain one RGB triple per point.
        local total = sim.insertPointsIntoPointCloud(cloud, 3, points, colors, 0.0)
        print(string.format("imported %s: %d points", obj.name, total))
    end
end

addTableReference(objectBounds, parent, metadata.table_alignment.enabled == true)
if ADD_FRANKA_PANDA ~= false then
    addFrankaPanda()
end
print("RGB-D point cloud import complete: " .. exportDir)
