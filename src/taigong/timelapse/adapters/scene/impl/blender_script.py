"""Runs inside Blender (its own Python 3.11), launched by blender.py:

    blender -b scene.blend --python blender_script.py -- '<json job>'

job = {"mode": "list"}                                     → prints the collections
job = {"mode": "render", "visible": [...], "passes": [...], "width": W, "height": H,
       "out_dir": "..."}                                   → writes <pass>.png into out_dir

Collections whose names start with "_" (boolean cutters, helpers) are never hidden or listed.
Segmentation is written as label ids (collection index + 1, 0 = background); blender.py
colours it. Depth is mist, near = bright. Lines are Freestyle, white on black.
"""

import glob
import json
import os
import sys

MARK = "TAIGONG_JSON:"


def _collections(scene):
    return [c for c in scene.collection.children if not c.name.startswith("_")]


def _layer_collections(view_layer):
    return {lc.name: lc for lc in view_layer.layer_collection.children}


def _mist_range(bpy, scene):
    """Mist start and depth: from the camera to just past the farthest part of the building
    (helpers such as the ground left out), the same for every stage of the scene."""
    from mathutils import Vector
    cam = scene.camera.matrix_world.translation
    dists = []
    for coll in _collections(scene):
        for obj in coll.all_objects:
            if obj.type != "MESH" or obj.hide_render:
                continue
            for corner in obj.bound_box:
                dists.append((obj.matrix_world @ Vector(corner) - cam).length)
    if not dists:
        return 0.1, 10.0
    return 0.0, max(dists) * 1.05


def _compositor(scene, passes, out_dir):
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.base_path = out_dir
    out.format.file_format = "PNG"
    out.format.color_depth = "8"
    out.file_slots.clear()

    def slot(name, socket, mode):
        out.file_slots.new(name)                     # returns the input socket in 4.x
        s = out.file_slots[len(out.file_slots) - 1]
        s.use_node_format = False
        s.format.file_format = "PNG"
        s.format.color_mode = mode
        s.format.color_depth = "8"
        tree.links.new(socket, out.inputs[name])

    if "depth" in passes:
        inv = tree.nodes.new("CompositorNodeInvert")
        tree.links.new(rl.outputs["Mist"], inv.inputs["Color"])
        slot("depth", inv.outputs["Color"], "BW")
    if "segmentation" in passes:
        div = tree.nodes.new("CompositorNodeMath")
        div.operation = "DIVIDE"
        div.inputs[1].default_value = 255.0
        tree.links.new(rl.outputs["IndexOB"], div.inputs[0])
        slot("segmentation", div.outputs["Value"], "BW")
    if "lines" in passes:
        black = tree.nodes.new("CompositorNodeRGB")
        black.outputs[0].default_value = (0, 0, 0, 1)
        over = tree.nodes.new("CompositorNodeAlphaOver")
        tree.links.new(black.outputs[0], over.inputs[1])
        tree.links.new(rl.outputs["Freestyle"], over.inputs[2])
        slot("lines", over.outputs["Image"], "BW")


def _render(bpy, job):
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    names = [c.name for c in _collections(scene)]
    unknown = [n for n in job["visible"] if n not in names]
    if unknown:
        raise ValueError(f"unknown collections {unknown}; scene has {names}")

    layers = _layer_collections(view_layer)
    for i, coll in enumerate(_collections(scene)):
        layers[coll.name].exclude = coll.name not in job["visible"]
        for obj in coll.all_objects:
            obj.pass_index = i + 1

    r = scene.render
    r.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    r.resolution_x, r.resolution_y, r.resolution_percentage = job["width"], job["height"], 100
    r.film_transparent = False
    scene.view_settings.view_transform = "Raw"      # values written as computed (ids, mist)
    scene.view_settings.look = "None"

    view_layer.use_pass_mist = "depth" in job["passes"]
    view_layer.use_pass_object_index = "segmentation" in job["passes"]
    r.use_freestyle = "lines" in job["passes"]
    if r.use_freestyle:
        view_layer.use_freestyle = True
        fs = view_layer.freestyle_settings
        fs.as_render_pass = True
        fs.crease_angle = 2.4                        # ~137°: box edges and frames are lines
        if not fs.linesets:
            fs.linesets.new("lines")
        for ls in fs.linesets:
            if ls.linestyle is None:
                ls.linestyle = bpy.data.linestyles.new("lines")
            ls.linestyle.color = (1, 1, 1)
            ls.linestyle.thickness = max(1.0, job["width"] / 512)

    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    bpy.context.view_layer.update()
    mist = scene.world.mist_settings
    mist.start, mist.depth = _mist_range(bpy, scene)
    mist.falloff = "LINEAR"

    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    _compositor(scene, job["passes"], out_dir)
    bpy.ops.render.render(write_still=False)

    written = {}
    for p in job["passes"]:
        frames = sorted(glob.glob(os.path.join(out_dir, f"{p}[0-9][0-9][0-9][0-9].png")))
        if not frames:
            raise RuntimeError(f"Blender wrote no {p} pass into {out_dir}")
        final = os.path.join(out_dir, f"{p}.png")
        os.replace(frames[-1], final)
        written[p] = final
    return {"passes": written, "collections": names}


def main():
    import bpy
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    if job["mode"] == "list":
        result = {"collections": [c.name for c in _collections(bpy.context.scene)]}
    else:
        result = _render(bpy, job)
    print(MARK + json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                           # make Blender exit non-zero with the reason
        print(f"TAIGONG_ERROR: {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
