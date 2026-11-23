# SPDX-License-Identifier: GPL-3.0-or-later
"""Montage's helpers for Blender shots: a believable shot in a few lines, with the data API
(fast, and no operator context to get wrong).

    from montage import camera, keyframes, look_at, material, primitive, text_object, three_point_light, world

    world("#0f1320", strength=0.6)
    gold = material("Gold", "#ffb43c", roughness=0.25, metallic=1.0)
    hero = primitive("sphere", name="Hero", size=1.2, location=(0, 0, 1.2), material=gold)
    keyframes(hero, "location", {0: (0, 0, 1.2), 47: (0, 0, 1.6)})
    text_object("Hello", size=0.5, location=(0, 0, 2.6), material=material("Ink", "#ffffff", emission="#ffffff"))
    cam = camera((0, -8, 2.5), lens=50)
    look_at(cam, hero)
    three_point_light(target=hero)

Colours are "#rrggbb" (sRGB, as a designer gives them) or (r, g, b) in linear light. Sizes are in
metres (Blender units); angles in degrees. Film frame N is scene frame frame_start + N.
"""
import math

import bmesh
import bpy
from mathutils import Euler, Vector

__all__ = ["camera", "keyframes", "look_at", "material", "primitive", "text_object", "three_point_light", "world"]


def _scene():
    return bpy.context.scene


def _link(ob):
    _scene().collection.objects.link(ob)
    return ob


def _lin(c):
    if c > 0.04045:
        return ((c + 0.055) / 1.055) ** 2.4
    return c / 12.92


def rgba(color):
    """'#rrggbb' (sRGB) or (r, g, b[, a]) linear, as linear RGBA."""
    if isinstance(color, str):
        h = color.lstrip("#")
        if len(h) != 6:
            raise ValueError("colour %r: use '#rrggbb'" % color)
        return (_lin(int(h[0:2], 16) / 255), _lin(int(h[2:4], 16) / 255), _lin(int(h[4:6], 16) / 255), 1.0)
    c = tuple(float(x) for x in color)
    return c + (1.0,) if len(c) == 3 else c


def _where(target):
    if hasattr(target, "matrix_world"):
        return target.matrix_world.translation.copy()
    return Vector(target)


def material(name, color="#cccccc", roughness=0.45, metallic=0.0, emission=None, strength=1.0):
    """A Principled BSDF material (made once per name; calling again updates it)."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    c = rgba(color)
    bsdf.inputs["Base Color"].default_value = c
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = rgba(emission)
        bsdf.inputs["Emission Strength"].default_value = strength
    m.diffuse_color = c  # what Workbench (the layout preset) shows
    m.metallic = metallic
    m.roughness = roughness
    return m


def _dims(size):
    if isinstance(size, (int, float)):
        return Vector((size, size, size))
    return Vector(size)


def primitive(kind, name=None, size=1.0, location=(0, 0, 0), rotation=(0, 0, 0), material=None, smooth=True, segments=48):
    """A mesh object built with bmesh: 'cube', 'sphere', 'cylinder', 'cone' or 'plane'.

    size is the object's full width (a number) or (x, y, z) dimensions; rotation is in degrees."""
    bm = bmesh.new()
    if kind == "cube":
        bmesh.ops.create_cube(bm, size=1.0)
    elif kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=max(8, segments // 2), radius=0.5)
    elif kind in ("cylinder", "cone"):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=0.5, radius2=0.5 if kind == "cylinder" else 0.0, depth=1.0)
    elif kind == "plane":
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    else:
        bm.free()
        raise ValueError("primitive kind %r: use cube, sphere, cylinder, cone or plane" % kind)
    d = _dims(size)
    bmesh.ops.scale(bm, vec=d, verts=bm.verts)
    me = bpy.data.meshes.new(name or kind.title())
    bm.to_mesh(me)
    bm.free()
    if smooth and kind != "cube" and kind != "plane":
        me.shade_smooth()
    ob = _link(bpy.data.objects.new(name or kind.title(), me))
    ob.location = location
    ob.rotation_euler = Euler([math.radians(a) for a in rotation])
    if material is not None:
        me.materials.append(material)
    return ob


def text_object(body, name=None, size=1.0, location=(0, 0, 0), rotation=(90, 0, 0), extrude=0.03, align="CENTER", material=None):
    """Text, centred, standing upright and facing -Y (towards a camera placed at negative y)."""
    cu = bpy.data.curves.new(name or "Text", type="FONT")
    cu.body = body
    cu.size = size
    cu.extrude = extrude
    cu.align_x = align
    cu.align_y = "CENTER"
    ob = _link(bpy.data.objects.new(name or "Text", cu))
    ob.location = location
    ob.rotation_euler = Euler([math.radians(a) for a in rotation])
    if material is not None:
        cu.materials.append(material)
    return ob


def look_at(ob, target, roll=0.0):
    """Turn `ob` so its -Z axis (where cameras and lights point) aims at `target` (a point or object)."""
    bpy.context.view_layer.update()
    direction = _where(target) - ob.matrix_world.translation
    if direction.length < 1e-9:
        return ob
    q = direction.to_track_quat("-Z", "Y")
    e = q.to_euler()
    if roll:
        e.rotate_axis("Z", math.radians(roll))
    ob.rotation_euler = e
    return ob


def camera(location=(0, -8, 3), lens=50.0, name="Camera", target=None):
    """A camera at `location`, made the scene's camera. Aim it with look_at (or pass target)."""
    cam = _link(bpy.data.objects.new(name, bpy.data.cameras.new(name)))
    cam.location = location
    cam.data.lens = lens
    _scene().camera = cam
    if target is not None:
        look_at(cam, target)
    return cam


def world(color="#14161c", strength=1.0):
    """The background: a flat colour that also lights the scene softly."""
    sc = _scene()
    w = sc.world or bpy.data.worlds.new("World")
    sc.world = w
    if w.node_tree is None:
        w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = w.node_tree.nodes.new("ShaderNodeBackground")
        out = next((n for n in w.node_tree.nodes if n.type == "OUTPUT_WORLD"), None) or w.node_tree.nodes.new("ShaderNodeOutputWorld")
        w.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = rgba(color)
    bg.inputs["Strength"].default_value = strength
    return w


def _area(name, location, target, energy, size, color):
    L = bpy.data.lights.new(name, type="AREA")
    L.energy = energy
    L.size = size
    L.color = rgba(color)[:3]
    ob = _link(bpy.data.objects.new(name, L))
    ob.location = location
    look_at(ob, target)
    return ob


def three_point_light(target=(0, 0, 0), distance=6.0, power=1.0, color="#ffffff"):
    """Key, fill and rim area lights around `target`, placed from the scene camera's side.

    Returns {"key", "fill", "rim"}; power scales all three."""
    t = _where(target)
    cam = _scene().camera
    if cam is not None:
        bpy.context.view_layer.update()
        v = cam.matrix_world.translation - t
        v.z = 0
        front = v.normalized() if v.length > 1e-6 else Vector((0, -1, 0))
    else:
        front = Vector((0, -1, 0))
    side = front.cross(Vector((0, 0, 1))).normalized()
    e = 1000.0 * power * (distance / 6.0) ** 2
    key = _area("Key", t + (front - side * 0.9).normalized() * distance + Vector((0, 0, distance * 0.6)), t, e, distance * 0.35, color)
    fill = _area("Fill", t + (front + side * 1.1).normalized() * distance + Vector((0, 0, distance * 0.25)), t, e * 0.35, distance * 0.5, color)
    rim = _area("Rim", t - front * distance + side * 0.4 + Vector((0, 0, distance * 0.7)), t, e * 0.7, distance * 0.25, color)
    return {"key": key, "fill": fill, "rim": rim}


def keyframes(ob, path, keys, interpolation="BEZIER"):
    """Animate `path` (for example "location" or "rotation_euler", in degrees for rotation_euler)
    with {scene frame: value}. Returns the object."""
    for frame, value in sorted(keys.items()):
        if path == "rotation_euler":
            value = [math.radians(a) for a in value]
        setattr(ob, path, value)
        ob.keyframe_insert(path, frame=frame)
    ad = ob.animation_data
    if ad and ad.action:
        for fc in _fcurves(ad.action):
            if fc.data_path == path:
                for kp in fc.keyframe_points:
                    kp.interpolation = interpolation
    return ob


def _fcurves(action):
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out
