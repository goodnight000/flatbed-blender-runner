# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene as data an agent can reason about before it spends a render."""
import json
import math
import os
from fractions import Fraction

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from . import render as R

GEOMETRY = ("MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL")
RANK = {"in": 0, "partly": 1, "out": 2, "behind": 3, None: 4}


def r3(v, nd=3):
    return [round(float(x), nd) for x in v]


def fps_of(r):
    fr = Fraction(r.fps) / Fraction(r.fps_base).limit_denominator(1001)
    return {"num": fr.numerator, "den": fr.denominator}


def size_of(scene, pct=None):
    r = scene.render
    p = r.resolution_percentage if pct is None else pct
    return max(1, r.resolution_x * p // 100), max(1, r.resolution_y * p // 100)


def structure(scene):
    r = scene.render
    return {
        "fps": fps_of(r),
        "width": r.resolution_x,
        "height": r.resolution_y,
        "frameStart": scene.frame_start,
        "frameEnd": scene.frame_end,
        "durationInFrames": max(1, scene.frame_end - scene.frame_start + 1),
    }


def _animated(idb):
    ad = getattr(idb, "animation_data", None)
    return bool(ad and (ad.action or len(ad.drivers)))


def _corners(ob, dg):
    ev = ob.evaluated_get(dg)
    return [ev.matrix_world @ Vector(c) for c in ev.bound_box]


def placement(scene, cam, pts):
    """Whether points (a box's corners) are in, partly in, or out of frame, and their box in pixels."""
    if cam is None:
        return None, None
    W, H = size_of(scene, 100)
    ndc = [world_to_camera_view(scene, cam, p) for p in pts]
    front = [p for p in ndc if p.z > 0]
    if not front:
        return "behind", None
    xs = [p.x for p in front]
    ys = [p.y for p in front]
    inside = sum(1 for p in ndc if p.z > 0 and 0 <= p.x <= 1 and 0 <= p.y <= 1)
    overlaps = max(xs) >= 0 and min(xs) <= 1 and max(ys) >= 0 and min(ys) <= 1
    if inside == len(ndc):
        where = "in"
    elif overlaps:
        where = "partly"
    else:
        where = "out"
    if where == "out":
        return where, None
    cl = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    box = [round(cl(min(xs)) * W), round((1 - cl(max(ys))) * H), round(cl(max(xs)) * W), round((1 - cl(min(ys))) * H)]
    return where, box


def _object(scene, cam, ob, dg):
    loc, rot, scl = ob.matrix_world.decompose()
    d = {"name": ob.name, "type": ob.type, "location": r3(loc), "rotation": r3([math.degrees(a) for a in rot.to_euler()], 1)}
    if any(abs(s - 1) > 1e-4 for s in scl):
        d["scale"] = r3(scl)
    if ob.parent:
        d["parent"] = ob.parent.name
    if ob.hide_render:
        d["hiddenInRender"] = True
    asset = ob.get("montage_asset")
    if asset is not None:
        d["asset"] = str(asset)
    parts = [c for c in ob.children_recursive if c.type in GEOMETRY and not c.hide_render] if ob.type == "EMPTY" and asset is not None else []
    if parts:
        # A model's root is its whole geometry: the box and the place in frame are the parts', together.
        d["parts"] = len(parts)
        pts = [p for c in parts for p in _corners(c, dg)]
        d["box"] = {"min": r3([min(p[i] for p in pts) for i in range(3)]), "max": r3([max(p[i] for p in pts) for i in range(3)])}
        where, fbox = placement(scene, cam, pts)
        if where:
            d["frame"] = where
        if fbox:
            d["frameBox"] = fbox
    elif ob.type in GEOMETRY:
        pts = _corners(ob, dg)
        d["box"] = {"min": r3([min(p[i] for p in pts) for i in range(3)]), "max": r3([max(p[i] for p in pts) for i in range(3)])}
        where, fbox = placement(scene, cam, pts)
        if where:
            d["frame"] = where
        if fbox:
            d["frameBox"] = fbox
        mats = [s.material.name for s in ob.material_slots if s.material]
        if mats:
            d["materials"] = mats
    elif ob.type in ("LIGHT", "EMPTY") and cam is not None:
        where, _b = placement(scene, cam, [ob.matrix_world.translation])
        if where:
            d["frame"] = where
    if ob.type == "FONT":
        d["text"] = ob.data.body
    if ob.type == "LIGHT":
        L = ob.data
        d["light"] = {"type": L.type, "energy": round(L.energy, 3), "color": r3(L.color)}
        if hasattr(L, "size") and L.type == "AREA":
            d["light"]["size"] = round(L.size, 3)
    if ob.type == "CAMERA":
        d["camera"] = {"lens": round(ob.data.lens, 2), "type": ob.data.type}
    mods = []
    for m in ob.modifiers:
        e = {"name": m.name, "type": m.type}
        if m.type in ("SUBSURF", "MULTIRES"):
            e["levels"] = m.levels
            e["renderLevels"] = m.render_levels
        if not m.show_render:
            e["render"] = False
        mods.append(e)
    if mods:
        d["modifiers"] = mods
    if _animated(ob) or (ob.data is not None and _animated(ob.data)):
        d["animated"] = True
    return d


def findings(scene, roots):
    """Warnings about the files and the cost: missing or outside textures, heavy modifiers. The
    agent-mistake checks (camera, light, framing, text, scale) are in validate.py."""
    out = []
    for img in bpy.data.images:
        if img.source not in ("FILE", "SEQUENCE") or img.packed_file:
            continue
        path = os.path.realpath(bpy.path.abspath(img.filepath))
        if not os.path.exists(path):
            out.append({"level": "fail", "code": "blender_missing_texture", "message": 'Image "%s" points at %s, which does not exist.' % (img.name, img.filepath), "hint": "Put the file in film/ and load it by its path next to the script: os.path.join(os.path.dirname(__file__), 'name.png')."})
        elif roots and not any(path.startswith(r + os.sep) for r in roots):
            out.append({"level": "look", "code": "blender_reads_outside_tree", "message": 'Image "%s" is read from %s, outside the film folder, so a change to it does not change the tree a still is named by.' % (img.name, img.filepath), "hint": "Copy the file into film/ and load it from there."})
    heavy = R.heaviest(scene)
    total = sum(h["estimatedSeconds"] for h in R.heaviest(scene, n=10**6))
    if total > 1.0:
        names = ", ".join("%s (%s, level %d)" % (h["object"], h["type"].title(), h["renderLevels"]) for h in heavy)
        out.append({"level": "look", "code": "blender_heavy_modifiers", "message": "Subdivision will cost about %.1f s of evaluation per final render; heaviest: %s." % (total, names), "hint": "Drafts cap it for you and list what they changed; for the final, lower render levels or use fewer subdivided objects."})
    return out


def describe(scene, roots, limit=60):
    dg = bpy.context.evaluated_depsgraph_get()
    cam = scene.camera
    objs = [_object(scene, cam, ob, dg) for ob in scene.objects]
    objs.sort(key=lambda d: (RANK.get(d.get("frame")), d["name"]))
    counts = {}
    for d in objs:
        k = d.get("frame", "n/a")
        counts[k] = counts.get(k, 0) + 1
    r = scene.render
    w = scene.world
    world = None
    if w and w.node_tree:
        bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            world = {"color": r3(bg.inputs["Color"].default_value[:3]), "strength": round(bg.inputs["Strength"].default_value, 3)}
    if w is not None and w.get("montage_hdri"):
        world = dict(world or {}, hdri=json.loads(w["montage_hdri"]))
    out = {
        "engine": r.engine,
        "camera": None,
        "resolution": [r.resolution_x, r.resolution_y],
        "percentage": r.resolution_percentage,
        "fps": fps_of(r),
        "frames": {"start": scene.frame_start, "end": scene.frame_end, "current": scene.frame_current, "offset": scene.frame_start},
        "world": world,
        "counts": counts,
        "objects": objs[:limit],
        "heaviestModifiers": R.heaviest(scene),
    }
    if len(objs) > limit:
        out["truncated"] = len(objs) - limit
    if cam is not None:
        loc, rot, _s = cam.matrix_world.decompose()
        fwd = rot @ Vector((0, 0, -1))
        out["camera"] = {"name": cam.name, "type": cam.data.type, "lens": round(cam.data.lens, 2), "location": r3(loc), "rotation": r3([math.degrees(a) for a in rot.to_euler()], 1), "forward": r3(fwd)}
    return out


def _render_hidden_collections(scene):
    """Collections that do not render: hidden for render themselves, or inside one that is."""
    hidden = set()

    def walk(coll, parent_hidden):
        h = parent_hidden or coll.hide_render
        if h:
            hidden.add(coll.name)
        for child in coll.children:
            walk(child, h)

    walk(scene.collection, False)
    return hidden


def renders(ob, hidden_collections):
    """Whether `ob` appears in a render: not hidden for render, and in no collection that is."""
    return not ob.hide_render and not any(c.name in hidden_collections for c in ob.users_collection)


class render_visibility:
    """Make the viewport show exactly what renders while rays are cast (scene.ray_cast sees the
    viewport): objects hidden only for render are hidden, objects hidden only in the viewport are
    shown. Everything is put back on exit."""

    def __init__(self, scene):
        self.scene = scene
        self.saver = R.Saver()
        self.unhidden = []

    def __enter__(self):
        hidden = _render_hidden_collections(self.scene)

        def layers(lc):
            yield lc
            for c in lc.children:
                yield from layers(c)

        for lc in layers(bpy.context.view_layer.layer_collection):
            if lc.collection.name not in hidden:
                self.saver.set(lc, "hide_viewport", False)
                self.saver.set(lc.collection, "hide_viewport", False)
        for ob in self.scene.objects:
            show = renders(ob, hidden)
            self.saver.set(ob, "hide_viewport", not show)
            if show and ob.hide_get():
                ob.hide_set(False)
                self.unhidden.append(ob)
        bpy.context.view_layer.update()
        return self

    def __exit__(self, *_exc):
        for ob in self.unhidden:
            ob.hide_set(True)
        self.saver.restore()
        bpy.context.view_layer.update()
        return False


def ray_grid(scene, nx, ny, region=None):
    """Cast nx*ny rays from the camera through the frame (or a region of it, in full-size pixels),
    against what renders: an object hidden for render never occludes, and one hidden only in the
    viewport is still hit.

    Returns {object name: share of the rays}, with None for rays that hit nothing (sky)."""
    with render_visibility(scene):
        return _ray_grid(scene, nx, ny, region)


def _ray_grid(scene, nx, ny, region=None):
    cam = scene.camera
    if cam is None:
        return {}
    dg = bpy.context.evaluated_depsgraph_get()
    W, H = size_of(scene, 100)
    tr, br, bl, tl = [cam.matrix_world @ v for v in cam.data.view_frame(scene=scene)]
    origin = cam.matrix_world.translation
    forward = (cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))).normalized()
    ortho = cam.data.type == "ORTHO"
    center = (tl + tr + bl + br) / 4
    x0, y0, w, h = (0, 0, W, H) if region is None else (region["x"], region["y"], region["width"], region["height"])
    hits = {}
    total = nx * ny
    for j in range(ny):
        v = (y0 + (j + 0.5) * h / ny) / H
        for i in range(nx):
            u = (x0 + (i + 0.5) * w / nx) / W
            p = tl + (tr - tl) * u + (bl - tl) * v
            if ortho:
                o, d = p - (center - origin), forward
            else:
                o, d = origin, (p - origin).normalized()
            ok, _loc, _n, _idx, ob, _m = scene.ray_cast(dg, o, d)
            key = ob.name if ok and ob is not None else None
            hits[key] = hits.get(key, 0) + 1
    return {k: v / total for k, v in hits.items()}


def shares(hits):
    out = [{"name": k, "share": round(v, 4)} for k, v in hits.items() if k is not None]
    out.sort(key=lambda d: -d["share"])
    return out, round(hits.get(None, 0.0), 4)
