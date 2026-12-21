"""Builds the container-home assembly scene (Track B), one collection per assembly.

    blender -b --factory-startup --python build_scene.py -- container-home.blend

Collections (what a stage can show):
  slab             concrete slab on the ground
  containers       three closed 20ft containers (two on the slab, one on top)
  containers_open  the same containers with window and door openings cut
  stair            external steel stair on the right side
  glazing          framed glass in every opening
  deck             timber deck in front
Helpers ("_" prefix, never hidden by the renderer): _ground, _cutters (opening cutters).

Stage sets for pilot-stages.yaml:
  s00_slab        slab
  s01_containers  slab, containers
  s02_openings    slab, containers_open, stair
  s03_finished    slab, containers_open, stair, glazing, deck
"""

import sys

L, W, H = 6.06, 2.44, 2.59        # 20ft container, metres
SLAB_TOP = 0.3


def main():
    import bpy
    from mathutils import Vector

    out = sys.argv[sys.argv.index("--") + 1]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def collection(name):
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        return c

    def box(coll, name, x0, y0, z0, x1, y1, z1):
        bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (x1 - x0, y1 - y0, z1 - z0)
        bpy.ops.object.transform_apply(scale=True)
        for c in obj.users_collection:
            c.objects.unlink(obj)
        coll.objects.link(obj)
        return obj

    ground = collection("_ground")
    box(ground, "ground", -100, -100, -0.05, 100, 100, 0)

    slab = collection("slab")
    box(slab, "slab", -7, -4, 0, 7, 4, SLAB_TOP)

    # Two containers side by side on the slab (front one faces the camera), one on top.
    x0 = -4.0
    spots = {"ground_front": (-2.6, SLAB_TOP), "ground_back": (0.16, SLAB_TOP),
             "upper": (-1.22, SLAB_TOP + H)}

    def container(coll, name, y0, z0):
        obj = box(coll, name, x0, y0, z0, x0 + L, y0 + W, z0 + H)
        mod = obj.modifiers.new("shell", "SOLIDIFY")
        mod.thickness, mod.offset = 0.05, -1
        return obj

    closed = collection("containers")
    for name, (y0, z0) in spots.items():
        container(closed, f"{name}_closed", y0, z0)

    # Openings on the front faces: a door and a wide window below, a long window above.
    cutters = collection("_cutters")
    openings = []                                      # (x0, z0, x1, z1, face y)
    gy, uy = spots["ground_front"][0], spots["upper"][0]
    g0, u0 = spots["ground_front"][1], spots["upper"][1]
    openings.append((x0 + 0.6, g0 + 0.1, x0 + 1.6, g0 + 2.2, gy))          # door
    openings.append((x0 + 2.3, g0 + 0.7, x0 + 5.4, g0 + 2.1, gy))          # window
    openings.append((x0 + 0.8, u0 + 0.7, x0 + 5.2, u0 + 2.1, uy))          # upper window
    for i, (a, b, c, d, fy) in enumerate(openings):
        cut = box(cutters, f"cutter_{i}", a, fy - 0.2, b, c, fy + 0.2, d)
        cut.hide_render = True
        cut.display_type = "WIRE"

    opened = collection("containers_open")
    for name, (y0, z0) in spots.items():
        obj = container(opened, f"{name}_open", y0, z0)
        cut = obj.modifiers.new("openings", "BOOLEAN")
        cut.operation, cut.operand_type, cut.collection = "DIFFERENCE", "COLLECTION", cutters

    stair = collection("stair")
    sx0, sx1 = x0 + L + 0.3, x0 + L + 1.3              # right of the containers
    steps = 14
    rise = H / steps
    for i in range(steps):
        y = gy + 0.25 * i
        box(stair, f"step_{i:02d}", sx0, y, SLAB_TOP + rise * i, sx1, y + 0.3, SLAB_TOP + rise * (i + 1))
    top_y = gy + 0.25 * steps
    box(stair, "landing", sx0 - 0.3, top_y, SLAB_TOP + H - 0.05, sx1, top_y + 1.2, SLAB_TOP + H)
    box(stair, "stringer", sx1, gy, SLAB_TOP, sx1 + 0.05, top_y + 1.2, SLAB_TOP + H + 1.0)

    glazing = collection("glazing")
    for i, (a, b, c, d, fy) in enumerate(openings):
        box(glazing, f"glass_{i}", a, fy + 0.02, b, c, fy + 0.04, d)
        box(glazing, f"frame_{i}_top", a, fy - 0.01, d - 0.06, c, fy + 0.05, d)
        box(glazing, f"frame_{i}_bottom", a, fy - 0.01, b, c, fy + 0.05, b + 0.06)
        mid = (a + c) / 2
        box(glazing, f"frame_{i}_mullion", mid - 0.03, fy - 0.01, b, mid + 0.03, fy + 0.05, d)

    deck = collection("deck")
    boards = 10
    for i in range(boards):
        x = -6.0 + i * 1.0
        box(deck, f"board_{i}", x, -4.0 + 0.05, SLAB_TOP, x + 0.95, gy - 0.05, SLAB_TOP + 0.12)

    # Fixed camera: ground-level three-quarter view from the front left, 35 mm.
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = 35
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = Vector((-7.5, -14.5, 1.7))
    target = Vector((0.0, 0.0, 2.9))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
