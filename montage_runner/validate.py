# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks that catch an agent's common mistakes before (and right after) a render: no camera,
nothing in frame, an unlit or blown-out scene, absurd scale or clipping, text off frame or
mirrored, a world volume that blacks out EEVEE's sky, light only Cycles draws in an EEVEE draft, and a
black or white frame. Each finding is `fail` (the picture is broken) or `look` (probably wrong),
names the object and, when the script made it, the file and line, with a hint that says the fix.

`scene_checks` runs once per load; `frame_checks` for the frame a still or describe looks at;
`image_checks` on the image a still wrote. They cost milliseconds: they read bounding boxes and
light settings, never the evaluated geometry."""
import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

GEOMETRY = ("MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL")
# Objects examined per frame: placement is a few microseconds each, so even big scenes stay fast.
MAX_OBJECTS = 2000
MAX_INSTANCES = 200_000


def _at(lines, name, f):
    where = lines.get(name)
    if where:
        f["file"], f["line"] = where
    return f


def _finding(level, code, message, hint, lines=None, name=None, frame=None):
    f = {"level": level, "code": code, "message": message, "hint": hint}
    if frame is not None:
        f["frame"] = frame
    return _at(lines or {}, name, f) if name else f


def _hidden_collections(scene):
    hidden = set()

    def walk(c, h):
        h = h or c.hide_render
        if h:
            hidden.add(c.name)
        for ch in c.children:
            walk(ch, h)

    walk(scene.collection, False)
    return hidden


def renderable(scene):
    hidden = _hidden_collections(scene)
    return [o for o in scene.objects if not o.hide_render and not any(c.name in hidden for c in o.users_collection)]


def _luma(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _world(scene):
    """(strength x brightness of the background, whether its colour is a texture, whether it has a volume)."""
    w = scene.world
    if w is None or w.node_tree is None:
        return (0.05 * _luma(w.color) if w else 0.0), False, False
    nt = w.node_tree
    out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD" and n.is_active_output), None) or next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None)
    if out is None:
        return 0.0, False, False
    volume = out.inputs["Volume"].is_linked
    surf = out.inputs["Surface"]
    if not surf.is_linked:
        return 0.0, False, volume
    bg = surf.links[0].from_node
    if bg.type != "BACKGROUND":
        return 1.0, True, volume
    col = bg.inputs["Color"]
    strength = bg.inputs["Strength"].default_value
    if col.is_linked:
        return strength * 0.5, True, volume
    return strength * _luma(col.default_value), False, volume


def _emissive(mat):
    nt = mat.node_tree if mat else None
    if not nt:
        return False
    for n in nt.nodes:
        if n.type == "EMISSION" and n.inputs["Strength"].default_value > 0:
            return True
        if n.type == "BSDF_PRINCIPLED" and n.inputs["Emission Strength"].default_value > 0 and (n.inputs["Emission Color"].is_linked or any(n.inputs["Emission Color"].default_value[:3])):
            return True
        if n.type == "SCRIPT":
            return True
    return False


def _lights(objs):
    return [o for o in objs if o.type == "LIGHT" and o.data.energy > 0]


def _instancer(o):
    """Whether `o` puts other geometry in the picture: geometry nodes, particles, vertex or face
    instancing, or an empty that instances a collection. (A text or curve object's own mesh also
    reaches the depsgraph as an instance, so it must not count.)"""
    return o.instance_type != "NONE" or any(m.type in ("NODES", "PARTICLE_SYSTEM") for m in getattr(o, "modifiers", ()))


def _points_box(o):
    """The box of a montage.scene scatter or array without walking its instances: the instance
    points are the mesh's vertices, the size comes from its sources. With 20,000 instances the whole
    check took 46 ms walking them and 5 ms this way. None for any other instancer."""
    import numpy as np

    me = o.data if o.type == "MESH" else None
    if me is None or "scale" not in me.attributes or not len(me.vertices):
        return None
    sources = []
    for m in o.modifiers:
        if m.type != "NODES" or m.node_group is None:
            continue
        for n in m.node_group.nodes:
            if n.bl_idname == "GeometryNodeObjectInfo" and n.inputs["Object"].default_value:
                sources.append(n.inputs["Object"].default_value)
            elif n.bl_idname == "GeometryNodeCollectionInfo" and n.inputs["Collection"].default_value:
                sources += list(n.inputs["Collection"].default_value.objects)
    if not sources:
        return None
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation)
    s = np.empty(len(me.vertices), dtype=np.float32)
    me.attributes["scale"].data.foreach_get("value", s)
    r = max(Vector(src.dimensions).length / 2 for src in sources) * float(np.abs(s).max()) * max(o.matrix_world.to_scale())
    lo, hi = co.min(axis=0) - r, co.max(axis=0) + r
    return Vector(lo.tolist()), Vector(hi.tolist())


def _boxes(scene, objs):
    """World-space corners per object; an object that instances things gets the box of its
    instances too (each instance as a sphere around its origin: cheap for a million)."""
    dg = bpy.context.evaluated_depsgraph_get()
    boxes = {}
    for o in objs[:MAX_OBJECTS]:
        if o.type not in GEOMETRY:
            continue
        ev = o.evaluated_get(dg)
        boxes[o.name] = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    instancers = {o.name for o in objs if _instancer(o)}
    inst = {}
    for name in list(instancers):
        box = _points_box(scene.objects[name])
        if box is not None:
            inst[name] = box
            instancers.discard(name)
    for i, di in enumerate(dg.object_instances if instancers else ()):
        if i >= MAX_INSTANCES:
            break
        if not di.is_instance or di.parent is None:
            continue
        name = di.parent.original.name
        if name not in instancers:
            continue
        m = di.matrix_world
        r = max(di.object.dimensions) / 2 * max(m.to_scale()) if di.object.type in GEOMETRY else 0.0
        p = m.translation
        lo, hi = inst.get(name, (None, None))
        lo = Vector((p.x - r, p.y - r, p.z - r)) if lo is None else Vector((min(lo.x, p.x - r), min(lo.y, p.y - r), min(lo.z, p.z - r)))
        hi = Vector((p.x + r, p.y + r, p.z + r)) if hi is None else Vector((max(hi.x, p.x + r), max(hi.y, p.y + r), max(hi.z, p.z + r)))
        inst[name] = (lo, hi)
    for name, (lo, hi) in inst.items():
        own = boxes.get(name, [])
        if own:
            lo = Vector([min([lo[k]] + [p[k] for p in own]) for k in range(3)])
            hi = Vector([max([hi[k]] + [p[k] for p in own]) for k in range(3)])
        boxes[name] = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    return boxes


def _placement(scene, cam, pts):
    ndc = [world_to_camera_view(scene, cam, p) for p in pts]
    front = [p for p in ndc if p.z > 0]
    if not front:
        return "behind", ndc
    xs, ys = [p.x for p in front], [p.y for p in front]
    inside = sum(1 for p in ndc if p.z > 0 and -1e-4 <= p.x <= 1 + 1e-4 and -1e-4 <= p.y <= 1 + 1e-4)
    if inside == len(ndc):
        return "in", ndc
    if max(xs) >= 0 and min(xs) <= 1 and max(ys) >= 0 and min(ys) <= 1:
        return "partly", ndc
    return "out", ndc


def _animated(o):
    ad = o.animation_data
    if ad and (ad.action or len(ad.drivers)):
        return True
    p = o.parent
    return bool(p and _animated(p)) or any(c.type in ("FOLLOW_PATH", "CHILD_OF") for c in o.constraints)


def scene_checks(scene, lines):
    """Checks that do not depend on the frame: camera, light, world volume, scale."""
    out = []
    objs = renderable(scene)
    cam = scene.camera
    if cam is None:
        cams = [o for o in scene.objects if o.type == "CAMERA"]
        if cams:
            out.append(_finding("fail", "blender_no_camera", 'The scene has a camera object ("%s") but scene.camera is not set, so nothing can render.' % cams[0].name, 'Set it: bpy.context.scene.camera = bpy.data.objects["%s"] (montage.scene.camera() does this).' % cams[0].name, lines, cams[0].name))
        else:
            out.append(_finding("fail", "blender_no_camera", "The scene has no camera, so nothing can render.", "Add one: from montage.scene import camera; camera(at=(0, -8, 2), aim=(0, 0, 1))."))
    strength, textured, volume = _world(scene)
    lights = _lights(objs)
    # Every object's materials, hidden ones too: a scatter's source is hidden and its instances
    # carry its material.
    emissive = any(_emissive(s.material) for o in scene.objects if o.type in GEOMETRY for s in o.material_slots if s.material)
    if scene.render.engine != "BLENDER_WORKBENCH" and not lights and not emissive and strength < 0.02:
        out.append(_finding("fail", "blender_no_light", "The scene has no light, no emissive material and a dark world: the render will be black.", "Light it: from montage.scene import sky, studio; sky(\"day\") or studio(aim=(0, 0, 1))."))
    if volume and scene.render.engine == "BLENDER_EEVEE":
        w = scene.world
        out.append(_finding("look", "blender_world_volume", 'The world "%s" has a volume: EEVEE fills all space with it, so the sky renders black and far objects fade out.' % w.name, "For haze use montage.scene.fog(amount=0.3), a mist pass that keeps the sky; for real fog put a Principled Volume on a box around the scene.", lines, None))
    for L in lights:
        if L.data.type == "SUN" and L.data.energy > 50:
            out.append(_finding("look", "blender_overlit", 'Sun "%s" has strength %g W/m2; daylight is about 3 to 10, so the frame will be white.' % (L.name, L.data.energy), "Sun strength is irradiance, not watts: try light(\"sun\", power=4).", lines, L.name))
    for o in objs:
        if o.type not in GEOMETRY:
            continue
        # The object's own scale and box: nothing is evaluated at load, where evaluating would pay
        # for every modifier at full level (the cost drafts exist to avoid).
        s = o.scale
        dims = o.dimensions
        if min(abs(s.x), abs(s.y), abs(s.z)) < 1e-6:
            out.append(_finding("look", "blender_absurd_scale", '"%s" has a scale of 0 on one axis, so it is flat or invisible.' % o.name, "Give it a non-zero scale.", lines, o.name))
        elif max(dims) > 10_000 or 0 < max(dims) < 1e-3:
            out.append(_finding("look", "blender_absurd_scale", '"%s" is %s across; Blender units are metres.' % (o.name, _metres(max(dims))), "Size it in metres (a person is 1.8, a room 5, a hill 100).", lines, o.name))
    return out


def _metres(x):
    return "%.3g km" % (x / 1000) if x >= 1000 else ("%.3g mm" % (x * 1000) if x < 0.01 else "%.3g m" % x)


def frame_checks(scene, lines, frame, preset=None):
    """Checks for one frame (already evaluated): what is in view, text, clipping, light on the subject."""
    out = []
    cam = scene.camera
    if cam is None:
        return out
    objs = renderable(scene)
    boxes = _boxes(scene, objs)
    if not boxes:
        out.append(_finding("fail", "blender_nothing_in_frame", "The scene has no geometry that renders.", "Add something to look at: from montage.scene import mesh; mesh(\"cube\").", frame=frame))
        return out
    cam_pos = cam.matrix_world.translation
    fwd = (cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))).normalized()
    seen, far_cut, sizes = [], [], []
    data = cam.data
    for name, pts in boxes.items():
        where, ndc = _placement(scene, cam, pts)
        if where in ("in", "partly"):
            seen.append(name)
            front = [p for p in ndc if p.z > 0]
            sizes.append(max(min(1, max(p.x for p in front)) - max(0, min(p.x for p in front)), min(1, max(p.y for p in front)) - max(0, min(p.y for p in front))))
            depth = max((p - cam_pos).dot(fwd) for p in pts)
            if data.type != "ORTHO" and depth > data.clip_end:
                far_cut.append((name, depth))
        o = scene.objects.get(name)
        if o is not None and o.type == "FONT":
            out += _text_checks(scene, cam, o, where, lines, frame)
    if not seen:
        out.append(_finding("fail", "blender_nothing_in_frame", "Nothing that renders is in the camera's view at frame %d." % frame, "Aim the camera at the subject: montage.scene.frame(subject) moves it until the subject fills the frame, or camera(at=..., aim=subject).", lines, cam.name, frame))
        return out
    if max(sizes) < 0.02:
        out.append(_finding("look", "blender_subject_tiny", "Everything in view is smaller than 2%% of the frame at frame %d: the camera is far from what it sees." % frame, "Move closer: montage.scene.frame(subject), or a longer lens.", lines, cam.name, frame))
    for name, depth in far_cut[:3]:
        out.append(_finding("look", "blender_clipped", '"%s" reaches %.0f m from the camera, past its clip_end of %g m, so its far part does not render.' % (name, depth, data.clip_end), "Raise it: camera(clip=(0.05, %d)) or cam.data.clip_end = %d." % (int(depth * 1.5) + 1, int(depth * 1.5) + 1), lines, name, frame))
    out += _light_checks(scene, objs, boxes, seen, lines, frame)
    if preset and (preset != "final" or scene.render.engine != "CYCLES"):
        out += _draft_checks(scene, objs, boxes, seen, preset, frame)
    return out


def _text_checks(scene, cam, o, where, lines, frame):
    out = []
    moving = _animated(o) or _animated(cam)
    if where == "partly":
        out.append(_finding("look" if moving else "fail", "blender_text_off_frame", 'Text "%s" ("%s") runs off the edge of the frame at frame %d.' % (o.name, o.data.body[:40], frame), "Make it smaller or move it in: text(..., fit=0.6) sizes it to 60% of the frame width.", lines, o.name, frame))
    elif where in ("out", "behind"):
        out.append(_finding("look", "blender_text_off_frame", 'Text "%s" ("%s") is outside the frame at frame %d.' % (o.name, o.data.body[:40], frame), "Move it into view, or aim the camera at it.", lines, o.name, frame))
    if where in ("in", "partly"):
        normal = (o.matrix_world.to_quaternion() @ Vector((0, 0, 1))).normalized()
        to_cam = (cam.matrix_world.translation - o.matrix_world.translation).normalized()
        c = normal.dot(to_cam)
        if c < -0.17:
            out.append(_finding("fail", "blender_text_mirrored", 'The camera sees text "%s" from behind, so it reads mirrored.' % o.name, "Turn it to face the camera: text() stands upright facing -Y; rotate it 180 degrees about Z, or pass face=camera.", lines, o.name, frame))
        elif c < 0.17:
            out.append(_finding("look", "blender_text_edge_on", 'Text "%s" is seen almost edge-on (%.0f degrees from facing the camera).' % (o.name, math.degrees(math.acos(max(-1, min(1, c))))), "Rotate it toward the camera: text(..., face=camera_object).", lines, o.name, frame))
    return out


def _irradiance(scene, objs, centre):
    """Rough light from lamps and the world at a point, in W/m2 (emitting surfaces not counted)."""
    strength, _textured, _vol = _world(scene)
    e = strength * math.pi
    for L in _lights(objs):
        d = L.data
        if d.type == "SUN":
            e += d.energy
            continue
        dist2 = max(0.01, (L.matrix_world.translation - centre).length_squared)
        e += d.energy / (4 * math.pi * dist2)
    return e


def _light_checks(scene, objs, boxes, seen, lines, frame):
    """A rough measure of light on what is in view: irradiance from each light at the subject's centre."""
    strength, textured, _vol = _world(scene)
    if any(_emissive(s.material) for o in objs if o.name in seen for s in o.material_slots if s.material):
        return []
    pts = [p for n in seen for p in boxes[n]]
    centre = sum(pts, Vector()) / len(pts)
    e = _irradiance(scene, objs, centre)
    if e < 0.05 and (_lights(objs) or strength > 0):
        return [_finding("look", "blender_underlit", "The lights put very little light on what is in view at frame %d (about %.3f W/m2; a lit scene has 1 to 10)." % (frame, e), "Brighten or move the lights closer: lights fall off with the square of distance (light(..., power=1000) at 5 m), or use sky(\"day\").", lines, None, frame)]
    return []


def _lit_by_emission(scene, objs, boxes, seen):
    """Whether what is in view is lit only by surfaces that emit light (a glowing moon over a
    hill): lamps and the world put almost nothing on the objects in view that do not glow, and
    something that renders glows. Cycles lights the rest from it; EEVEE barely does."""
    glows = {o.name for o in scene.objects if o.type in GEOMETRY and any(_emissive(s.material) for s in o.material_slots if s.material)}
    if not glows:
        return False
    lit = [n for n in seen if n not in glows and n in boxes]
    if not lit:
        return False
    pts = [p for n in lit for p in boxes[n]]
    return _irradiance(scene, objs, sum(pts, Vector()) / len(pts)) < 0.05


def _glass(mat):
    """A material light passes through: a Principled BSDF mostly transmitting, or a Glass or Refraction BSDF."""
    nt = mat.node_tree if mat else None
    if not nt:
        return False
    for n in nt.nodes:
        if n.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
            return True
        if n.type == "BSDF_PRINCIPLED":
            t = n.inputs.get("Transmission Weight")
            if t is not None and (t.is_linked or t.default_value >= 0.5):
                return True
    return False


def _instanced_sources(o):
    """The objects an instancer copies into the picture: the sources of its geometry nodes (an
    Object Info or Collection Info node, which montage.scene's array and scatter use, hiding the
    source itself) and an empty's instanced collection. Their materials are what the copies wear."""
    out = []
    for m in getattr(o, "modifiers", ()):
        if m.type != "NODES" or not m.show_render or m.node_group is None:
            continue
        for n in m.node_group.nodes:
            if n.type == "OBJECT_INFO" and n.inputs["Object"].default_value is not None:
                out.append(n.inputs["Object"].default_value)
            elif n.type == "COLLECTION_INFO" and n.inputs["Collection"].default_value is not None:
                out.extend(n.inputs["Collection"].default_value.all_objects)
    if o.instance_type == "COLLECTION" and o.instance_collection is not None:
        out.extend(o.instance_collection.all_objects)
    return out


def _wears_glass(o):
    """Whether `o` shows glass: its own materials, or those of what it instances (review of #176:
    glass copied by array or scatter was missed, its source hidden and the instancer bare)."""
    for x in [o] + _instanced_sources(o):
        if any(_glass(sl.material) for sl in getattr(x, "material_slots", []) if sl.material):
            return True
    return False


def _draft_checks(scene, objs, boxes, seen, preset, frame):
    """Light EEVEE and Workbench (a draft, or a final the script renders in EEVEE) cannot draw, which Cycles does."""
    if preset == "cycles":
        return []
    why = []
    cam = scene.camera
    # A final the script renders in EEVEE is checked for glass only (blender-2); the other limits are a draft's.
    draft = preset != "final"
    if draft and cam is not None and cam.data.type in ("PANO", "CUSTOM"):
        why.append("the %s camera" % ("panoramic" if cam.data.type == "PANO" else "OSL"))
    if draft and any(n.type == "SCRIPT" for o in objs for s in o.material_slots if s.material and s.material.node_tree for n in s.material.node_tree.nodes):
        why.append("OSL shaders")
    if draft and _lit_by_emission(scene, objs, boxes, seen):
        why.append("light from glowing surfaces onto the rest (no lamp lights what is in view)")
    # blender-2: EEVEE shows only the sky's light through a transmitting surface, never what is
    # behind or inside it (a liquid in a bottle), and under a dark sky it renders near black.
    # Measured on Blender 5.3: raytracing, raytraced refraction, slab thickness and blended
    # rendering each still hid an object inside the glass; Cycles showed it.
    glass = sorted({n for n in seen if (o := scene.objects.get(n)) is not None and _wears_glass(o)})
    if glass:
        why.append("what is behind or inside glass (%s): it shows only the sky's light through it, near black under a dark sky" % ", ".join(glass[:3]))
    if not why:
        return []
    engine = "Workbench" if preset == "layout" or scene.render.engine == "BLENDER_WORKBENCH" and preset == "final" else "EEVEE"
    hint = 'Render the final in Cycles: shot(engine="cycles"); preset "cycles" shows the frame as a fast Cycles draft first.' if preset == "final" else 'Ask for preset "cycles": a denoised Cycles draft at half size (0.12 to 0.21 s a frame on an M3 Pro\'s GPU once warm).'
    return [_finding("look", "blender_draft_differs", "This %s still renders with %s, which cannot show %s; Cycles can." % (preset, engine, " or ".join(why)), hint, frame=frame)]


def image_checks(path, frame):
    """After a render: a frame that is black or white all over is almost always a mistake."""
    import numpy as np

    img = bpy.data.images.load(path, check_existing=False)
    try:
        img.scale(32, 18)
        a = np.empty(32 * 18 * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
    finally:
        bpy.data.images.remove(img)
    rgb = a.reshape(-1, 4)[:, :3]
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    if float(luma.max()) < 0.02:
        return [_finding("look", "blender_black_frame", "Frame %d rendered black." % frame, "Usual causes: no light reaching the camera, the camera inside an object, a world volume (EEVEE), or exposure far down. describe lists lights and what is in view.", frame=frame)]
    if float(luma.min()) > 0.97:
        return [_finding("look", "blender_white_frame", "Frame %d rendered white all over." % frame, "Usual causes: a sun with strength in watts (use 3 to 10), a light inside the camera's view at close range, or exposure far up.", frame=frame)]
    return []
