# SPDX-License-Identifier: GPL-3.0-or-later
"""montage.scene: a compact scene library for agents, on Blender's data API (no operators).

`montage help blender` (or describe with help "blender") is its reference. Every function returns
the bpy datablock it made, takes **raw for any other Blender property, and leaves plain bpy usable
beside it. Units: metres, degrees, film frames from 0; colours "#rrggbb" (sRGB) or (r, g, b) linear.
"""
import hashlib
import json
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise

from montage import rgba

__all__ = [
    "shot", "camera", "frame", "orbit", "move", "shake",
    "light", "studio", "sky", "fog",
    "look", "nodes", "osl",
    "mesh", "lathe", "backdrop", "terrain", "room", "text",
    "array", "scatter",
    "key", "spin",
    "film", "lens", "on_frame",
]

_PKG = os.path.dirname(os.path.realpath(__file__))
# Object name -> (file, line) of the script line that made it, for findings at a line.
CREATED = {}
_HOOKS = {}


def _reset():
    """Called by the runner before every load: nothing from the last scene survives."""
    CREATED.clear()
    _HOOKS.clear()


def _caller():
    f = sys._getframe(1)
    while f is not None and os.path.dirname(os.path.realpath(f.f_code.co_filename)) == _PKG:
        f = f.f_back
    return (os.path.realpath(f.f_code.co_filename), f.f_lineno) if f is not None else None


def _here(path):
    """A path relative to the calling script's folder (film/)."""
    if os.path.isabs(path):
        return path
    c = _caller()
    return os.path.join(os.path.dirname(c[0]) if c else os.getcwd(), path)


def _made(ob):
    c = _caller()
    if c:
        CREATED[ob.name] = c
    return ob


def _sc():
    return bpy.context.scene


def _link(ob):
    _sc().collection.objects.link(ob)
    return ob


def _sf(f):
    return _sc().frame_start + f


def _v(x):
    if isinstance(x, str):
        ob = bpy.data.objects.get(x)
        if ob is None:
            raise KeyError('no object "%s"; objects: %s' % (x, ", ".join(sorted(o.name for o in bpy.data.objects)[:20])))
        x = ob
    if hasattr(x, "matrix_world"):
        bpy.context.view_layer.update()
        return x.matrix_world.translation.copy()
    return Vector(x)


def _obj(x):
    return bpy.data.objects[x] if isinstance(x, str) else x


def _rad(r):
    return Euler([math.radians(a) for a in r])


def _aim(ob, target, roll=0.0):
    bpy.context.view_layer.update()
    d = _v(target) - ob.matrix_world.translation
    if d.length > 1e-9:
        e = d.to_track_quat("-Z", "Y").to_euler()
        if roll:
            e.rotate_axis("Z", math.radians(roll))
        ob.rotation_euler = e
    return ob


def _track(ob, target):
    c = ob.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis, c.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return c


def _closest(word, names):
    import difflib

    return difflib.get_close_matches(word, list(names), n=3, cutoff=0.5)


def _raw(things, raw):
    """Set any other Blender property: on the first of `things` that has it."""
    for k, v in raw.items():
        for t in things:
            if t is not None and hasattr(t, k):
                setattr(t, k, rgba(v)[: len(getattr(t, k))] if isinstance(v, str) and v.startswith("#") else v)
                break
        else:
            names = set()
            for t in things:
                if t is not None:
                    names.update(p.identifier for p in t.bl_rna.properties)
            close = _closest(k, names)
            raise TypeError("unknown setting %r%s" % (k, "; did you mean %s?" % " or ".join(close) if close else ""))


def _tan_half(cam):
    """Half the horizontal and vertical field of view, as tangents (perspective cameras)."""
    r = _sc().render
    W, H = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
    d = cam.data
    fit = d.sensor_fit
    t = (d.sensor_height if fit == "VERTICAL" else d.sensor_width) / 2 / d.lens
    if fit == "VERTICAL" or (fit == "AUTO" and H > W):
        return t * W / H, t
    return t, t * H / W


# ---------------------------------------------------------------------------------------- shot


def shot(width=1920, height=1080, fps=24, frames=96, engine="eevee", samples=64, transparent=False, **raw):
    """Size, frame rate, length in frames (film frame 0 is scene frame 0), engine and samples."""
    sc = _sc()
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(width), int(height), 100
    if abs(fps - round(fps)) < 1e-6:
        r.fps, r.fps_base = int(round(fps)), 1.0
    elif abs(fps * 1.001 - round(fps * 1.001)) < 1e-4:
        r.fps, r.fps_base = int(round(fps * 1.001)), 1.001
    else:
        r.fps = max(1, math.ceil(fps))
        r.fps_base = r.fps / fps
    sc.frame_start, sc.frame_end = 0, max(0, int(frames) - 1)
    eng = {"eevee": "BLENDER_EEVEE", "cycles": "CYCLES", "workbench": "BLENDER_WORKBENCH"}.get(engine)
    if eng is None:
        raise ValueError("engine %r: use eevee, cycles or workbench" % engine)
    r.engine = eng
    if eng == "BLENDER_EEVEE":
        sc.eevee.taa_render_samples = samples
    elif eng == "CYCLES":
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
    r.film_transparent = transparent
    sc.view_settings.view_transform = "AgX"
    _raw([sc, r], raw)
    return sc


# -------------------------------------------------------------------------------------- camera


def camera(at=(0, -8, 2), aim=(0, 0, 1), lens=50, focus=None, fstop=2.8, clip=(0.05, 2000), name="Camera", **raw):
    """A camera at `at` looking at `aim` (a point, or an object it keeps following); the scene's camera."""
    ob = _link(bpy.data.objects.new(name, bpy.data.cameras.new(name)))
    ob.location = at
    d = ob.data
    d.lens = lens
    d.clip_start, d.clip_end = clip
    if focus is not None:
        d.dof.use_dof = True
        d.dof.aperture_fstop = fstop
        if isinstance(focus, (int, float)):
            d.dof.focus_distance = focus
        else:
            d.dof.focus_object = _obj(focus)
    if hasattr(aim, "matrix_world") or isinstance(aim, str):
        _track(ob, _obj(aim))
    elif aim is not None:
        _aim(ob, aim)
    _sc().camera = ob
    _raw([ob, d], raw)
    return _made(ob)


def _corners(objs):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        o = _obj(o)
        ev = o.evaluated_get(dg)
        if o.type in ("MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL"):
            pts += [ev.matrix_world @ Vector(c) for c in ev.bound_box]
        else:
            pts.append(o.matrix_world.translation.copy())
    # Only objects that instance things (a text's own mesh is a depsgraph instance too).
    names = {_obj(o).name for o in objs if _obj(o).instance_type != "NONE" or any(m.type in ("NODES", "PARTICLE_SYSTEM") for m in _obj(o).modifiers)}
    for inst in dg.object_instances if names else ():
        if inst.is_instance and inst.parent and inst.parent.original.name in names:
            pts += [inst.matrix_world @ Vector(c) for c in inst.object.bound_box]
    return pts


def frame(*objects, cam=None, margin=0.1):
    """Move the camera along its line of sight until these objects (default: all) fill the frame."""
    sc = _sc()
    cam = _obj(cam) if cam is not None else sc.camera
    if cam is None:
        raise ValueError("frame() needs a camera: call camera() first")
    objs = objects or [o for o in sc.objects if o.type in ("MESH", "CURVE", "FONT") and not o.hide_render]
    pts = _corners(objs)
    if not pts:
        raise ValueError("frame(): nothing to frame")
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    centre = (lo + hi) / 2
    for c in list(cam.constraints):
        if c.type in ("TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"):
            cam.constraints.remove(c)
    bpy.context.view_layer.update()
    d = centre - cam.matrix_world.translation
    if d.length < 1e-6:
        d = Vector((0, 1, 0))
    d.normalize()
    q = d.to_track_quat("-Z", "Y")
    right, up = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0))
    k = max(0.01, 1 - 2 * margin)
    if cam.data.type == "ORTHO":
        w = max(abs((p - centre).dot(right)) for p in pts) * 2 / k
        h = max(abs((p - centre).dot(up)) for p in pts) * 2 / k
        r = sc.render
        cam.data.ortho_scale = max(w, h * r.resolution_x / max(1, r.resolution_y))
        t = (hi - lo).length + 1
    else:
        th, tv = _tan_half(cam)
        t = 0.0
        for p in pts:
            o = p - centre
            z = o.dot(d)
            t = max(t, abs(o.dot(right)) / (th * k) - z, abs(o.dot(up)) / (tv * k) - z)
        t = max(t, cam.data.clip_start * 2)
    cam.location = centre - d * t
    cam.rotation_euler = q.to_euler()
    return cam


def orbit(around=(0, 0, 0), radius=6, height=2, turns=1.0, start=0, lens=50, frames=None, cam=None):
    """A camera circling `around` at an even speed; the loop is seamless."""
    centre = _v(around)
    pivot = _link(bpy.data.objects.new("Orbit", None))
    pivot.location = centre
    if cam is None:
        cam = camera(at=(0, 0, 0), aim=None, lens=lens)
    else:
        cam = _obj(cam)
    cam.parent = pivot
    cam.location = (0, -radius, height)
    bpy.context.view_layer.update()
    _aim(cam, centre)
    # The camera's rotation was taken in world space; with the parent unrotated at frame 0 it is the same locally.
    spin(pivot, turns=turns, frames=frames, start=start)
    _sc().camera = cam
    _made(pivot)
    return cam


EASE = {
    "smooth": ("BEZIER", None),
    "linear": ("LINEAR", None),
    "constant": ("CONSTANT", None),
    "in": ("CUBIC", "EASE_IN"),
    "out": ("CUBIC", "EASE_OUT"),
    "in-out": ("CUBIC", "EASE_IN_OUT"),
    "bounce": ("BOUNCE", "EASE_OUT"),
    "elastic": ("ELASTIC", "EASE_OUT"),
    "back": ("BACK", "EASE_OUT"),
}


def move(ob, keys, aim=None, ease="smooth"):
    """Move `ob` through {frame: (x, y, z)}; with aim it keeps looking at a point or object."""
    ob = _obj(ob)
    key(ob, "location", keys, ease=ease)
    if aim is not None:
        for c in list(ob.constraints):
            if c.type == "TRACK_TO":
                ob.constraints.remove(c)
        if hasattr(aim, "matrix_world") or isinstance(aim, str):
            target = _obj(aim)
        else:
            target = _link(bpy.data.objects.new(ob.name + " aim", None))
            target.location = aim
        _track(ob, target)
    return ob


def shake(ob, amount=0.03, turn=0.4, speed=1.0, seed=1):
    """Handheld wobble: noise of `amount` metres and `turn` degrees on top of any animation."""
    ob = _obj(ob)
    for path in ("location", "rotation_euler"):
        if not _fcurves(ob, path):
            ob.keyframe_insert(path, frame=_sf(0))
    for i, fc in enumerate(_fcurves(ob, "location") + _fcurves(ob, "rotation_euler")):
        m = fc.modifiers.new("NOISE")
        m.strength = 2 * (amount if fc.data_path == "location" else math.radians(turn))
        m.scale = max(1.0, 12.0 / max(speed, 1e-3))
        m.phase = seed * 7.31 + i * 13.17
    return ob


# -------------------------------------------------------------------------------------- lights


_POWER = {"AREA": 500.0, "POINT": 500.0, "SPOT": 800.0, "SUN": 3.0}


def light(kind="area", at=(3, -3, 4), aim=(0, 0, 1), power=None, color="#ffffff", size=1.0, name=None, **raw):
    """A light: area, point, spot or sun. power is watts (sun: W/m2); size is metres (sun: degrees)."""
    k = kind.upper()
    if k not in _POWER:
        raise ValueError("light kind %r: use area, point, spot or sun" % kind)
    L = bpy.data.lights.new(name or kind.title(), k)
    L.energy = _POWER[k] if power is None else power
    L.color = rgba(color)[:3]
    if k == "AREA":
        L.size = size
    elif k == "SUN":
        L.angle = math.radians(size)
    else:
        L.shadow_soft_size = size / 2
    ob = _link(bpy.data.objects.new(L.name, L))
    ob.location = at
    if aim is not None:
        if hasattr(aim, "matrix_world") or isinstance(aim, str):
            _track(ob, _obj(aim))
        else:
            _aim(ob, aim)
    _raw([ob, L], raw)
    return _made(ob)


def studio(aim=(0, 0, 1), distance=6, power=1.0, key="#ffffff", fill="#ffffff", rim="#ffffff"):
    """Key, fill and rim area lights around `aim`, from the camera's side. Returns {key, fill, rim}."""
    t = _v(aim)
    cam = _sc().camera
    front = Vector((0, -1, 0))
    if cam is not None:
        bpy.context.view_layer.update()
        v = cam.matrix_world.translation - t
        v.z = 0
        if v.length > 1e-6:
            front = v.normalized()
    side = front.cross(Vector((0, 0, 1))).normalized()
    e = 1000.0 * power * (distance / 6.0) ** 2
    out = {
        "key": light("area", t + (front - side * 0.9).normalized() * distance + Vector((0, 0, distance * 0.6)), t, e, key, distance * 0.35, "Key"),
        "fill": light("area", t + (front + side * 1.1).normalized() * distance + Vector((0, 0, distance * 0.25)), t, e * 0.35, fill, distance * 0.5, "Fill"),
        "rim": light("area", t - front * distance + side * 0.4 + Vector((0, 0, distance * 0.7)), t, e * 0.7, rim, distance * 0.25, "Rim"),
    }
    for ob in out.values():
        _made(ob)
    return out


def _world():
    sc = _sc()
    w = sc.world or bpy.data.worlds.new("World")
    sc.world = w
    if w.node_tree is None:
        w.use_nodes = True
    return w


def _clear(nt, keep):
    for n in list(nt.nodes):
        if n.type != keep:
            nt.nodes.remove(n)
    return next((n for n in nt.nodes if n.type == keep), None) or nt.nodes.new({"OUTPUT_WORLD": "ShaderNodeOutputWorld", "OUTPUT_MATERIAL": "ShaderNodeOutputMaterial"}[keep])


_SKIES = {
    # zenith, horizon, ground, sun elevation, sun colour, sun power
    # Dusk: blue-purple overhead through violet to an orange horizon (a dark zenith mixed with
    # orange in linear light stays orange most of the way up, measured in the agent eval).
    "dusk": (("#3b4a9e", "#ff8a3d", "#221a2e", "#8a5aa8"), 3, "#ff9a55", 2.5),
    "night": (("#02040c", "#0d1734", "#040508"), 25, "#9db4ff", 0.25),
    "overcast": (("#aeb7c2", "#c9ced4", "#5d6066"), None, None, 0),
    "studio": (("#2a2c30", "#2a2c30", "#1c1d20"), None, None, 0),
    "day": (None, 45, "#fff4e6", 4.0),
    "golden": (None, 8, "#ffb46b", 3.0),
}


def sky(preset="day", strength=1.0, sun=True, heading=200):
    """The world: day, golden, dusk, night, overcast, studio, a "#colour", or (zenith, horizon[, ground]).

    Presets with a sun add a matching sun light from compass `heading` (degrees; 0 is +Y, 90 is +X);
    day and golden then turn their sky's own sun disc off, so the sun lights the scene once. With
    sun=False the disc is the sun (Blender 5.3 lights with it in EEVEE too)."""
    w = _world()
    nt = w.node_tree
    out = _clear(nt, "OUTPUT_WORLD")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    elev, sun_color, sun_power, tex = None, None, 0, None
    if isinstance(preset, str) and preset.startswith("#"):
        bg.inputs["Color"].default_value = rgba(preset)
    elif isinstance(preset, (tuple, list)):
        _gradient(nt, bg, list(preset))
    elif preset in _SKIES:
        cols, elev, sun_color, sun_power = _SKIES[preset]
        if cols is None:
            tex = nt.nodes.new("ShaderNodeTexSky")
            tex.sky_type = "MULTIPLE_SCATTERING"
            tex.sun_elevation = math.radians(elev)
            tex.sun_rotation = math.radians(heading)
            nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
            strength *= 0.3
        else:
            _gradient(nt, bg, list(cols))
    else:
        raise ValueError("sky %r: use day, golden, dusk, night, overcast, studio, '#rrggbb' or (zenith, horizon[, ground])" % (preset,))
    bg.inputs["Strength"].default_value = strength
    if sun and elev is not None and sun_power:
        if tex is not None:
            # Since Blender 5.3 the disc lights the scene in EEVEE as well as Cycles, so beside the
            # lamp it lit "day" twice (mean 0.80 to 0.89, measured); off, 5.3 renders as 5.2.2 did.
            tex.sun_disc = False
        h, e = math.radians(heading), math.radians(elev)
        toward = Vector((math.sin(h) * math.cos(e), math.cos(h) * math.cos(e), math.sin(e)))
        light("sun", at=tuple(toward * 50), aim=(0, 0, 0), power=sun_power, color=sun_color, size=1.0 if elev > 5 else 2.0, name="Sun")
    return w


def _gradient(nt, bg, cols):
    """Ground below the horizon, the horizon colour at it, the zenith from about 25 degrees up;
    a fourth colour sits between horizon and zenith."""
    zen, hor = cols[0], cols[1]
    gnd = cols[2] if len(cols) > 2 else cols[1]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value, rng.inputs["From Max"].default_value = -0.05, 0.45
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, rgba(gnd)
    el[1].position, el[1].color = 1.0, rgba(zen)
    el.new(0.1).color = rgba(hor)
    if len(cols) > 3:
        el.new(0.4).color = rgba(cols[3])
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])


def fog(amount=0.3, color="#c8d0e0", start=5.0, depth=200.0):
    """Distance haze over the picture (a mist pass in the compositor, so the sky stays visible)."""
    sc = _sc()
    _world().mist_settings.start, _world().mist_settings.depth = start, depth
    _world().mist_settings.falloff = "QUADRATIC"
    st = json.loads(sc.get("montage_film", "{}"))
    st["fog"] = {"amount": amount, "color": list(rgba(color))}
    sc["montage_film"] = json.dumps(st)
    _build_film(sc)
    return sc


# ------------------------------------------------------------------------------------ materials


_LOOKS = {
    "matte": ("#bdbdbd", {"roughness": 0.9}),
    "plastic": ("#d23a2a", {"roughness": 0.35}),
    "glossy": ("#d23a2a", {"roughness": 0.08, "coat_weight": 0.6}),
    "metal": ("#b8b8b8", {"metallic": 1.0, "roughness": 0.3}),
    "chrome": ("#f0f0f0", {"metallic": 1.0, "roughness": 0.03}),
    "gold": ((1.0, 0.56, 0.17), {"metallic": 1.0, "roughness": 0.18}),
    "copper": ((0.93, 0.42, 0.25), {"metallic": 1.0, "roughness": 0.22}),
    "brushed": ("#b8b8b8", {"metallic": 1.0, "roughness": 0.3, "anisotropic": 0.85}),
    "glass": ("#ffffff", {"roughness": 0.0, "transmission_weight": 1.0, "ior": 1.45}),
    "emissive": ("#7fd4ff", {"emission_strength": 6.0}),
    "rubber": ("#202020", {"roughness": 0.75}),
    "clay": ("#c9b8a6", {"roughness": 0.8}),
    "concrete": ("#8a8a85", {"roughness": 0.85}),
    "wet": ("#1c1d20", {"roughness": 0.05, "coat_weight": 1.0}),
}
_ALIASES = {
    "color": "base_color", "colour": "base_color", "specular": "specular_ior_level", "emission": "emission_color",
    "transmission": "transmission_weight", "subsurface": "subsurface_weight", "clearcoat": "coat_weight",
    "clearcoat_roughness": "coat_roughness", "sheen": "sheen_weight",
}


def _principled(m):
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    p = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if p is None:
        out = _clear(nt, "OUTPUT_MATERIAL")
        p = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    return p


def _set_input(node, k, v):
    key = _ALIASES.get(k, k)
    byname = {s.name.lower().replace(" ", "_"): s for s in node.inputs if getattr(s, "enabled", True)}
    s = byname.get(key)
    if s is None:
        close = _closest(key, byname)
        raise KeyError("%s has no input %r%s" % (node.bl_label, k, "; did you mean %s?" % " or ".join(close) if close else ""))
    _value(s, v)


def look(preset="matte", color=None, name=None, on=None, **inputs):
    """A material from a preset, with any Principled input by name (roughness=0.2, coat_weight=1).

    on= assigns it to objects (an object, a name or a list), replacing their materials."""
    if preset not in _LOOKS:
        raise ValueError("look %r: presets are %s" % (preset, ", ".join(_LOOKS)))
    base, settings = _LOOKS[preset]
    c = rgba(color if color is not None else base)
    # Blender truncates datablock names: hash the full settings instead of embedding a tuple.
    # Only an explicit name requests an update to a material with different settings.
    identity = hashlib.sha256(repr((c, sorted(inputs.items()))).encode("utf-8")).hexdigest()[:16]
    nm = name or (preset if color is None and not inputs else "%s %s" % (preset, identity))
    m = bpy.data.materials.get(nm) or bpy.data.materials.new(nm)
    p = _principled(m)
    vals = dict(settings)
    if preset == "emissive":
        vals.update(base_color=(0, 0, 0, 1), emission_color=c)
    else:
        vals["base_color"] = c
    vals.update(inputs)
    for k, v in vals.items():
        _set_input(p, k, v)
    m.diffuse_color = c
    m.roughness = float(vals.get("roughness", 0.5))
    m.metallic = float(vals.get("metallic", 0.0))
    if on is not None:
        for ob in on if isinstance(on, (list, tuple)) else [on]:
            ob = _obj(ob)
            if ob.data is None or not hasattr(ob.data, "materials"):
                raise TypeError("%s (%s) cannot take a material" % (ob.name, ob.type))
            ob.data.materials.clear()
            ob.data.materials.append(m)
            for s in ob.material_slots:
                s.link = "DATA"
    return m


def _as_material(target):
    if isinstance(target, str):
        target = bpy.data.materials.get(target) or bpy.data.materials.new(target)
    return target


# ---------------------------------------------------------------------- node graphs from code


_NODE_ALIASES = {
    "principled": "BsdfPrincipled", "emission": "Emission", "noise": "TexNoise", "voronoi": "TexVoronoi",
    "wave": "TexWave", "gradient": "TexGradient", "image": "TexImage", "ramp": "ValToRGB", "coords": "TexCoord",
    "mapping": "Mapping", "bump": "Bump", "mix": "Mix", "math": "Math", "fresnel": "Fresnel", "layer": "LayerWeight",
    "mix_shader": "MixShader", "add_shader": "AddShader", "transparent": "BsdfTransparent", "glass": "BsdfGlass",
    "diffuse": "BsdfDiffuse", "shader_to_rgb": "ShaderToRGB", "volume": "VolumePrincipled", "separate": "SeparateXYZ",
    "glare": "Glare", "blur": "Blur", "lens": "Lensdist", "balance": "ColorBalance", "exposure": "Exposure", "hue_sat": "HueSat",
}
_PREFIXES = {
    "ShaderNodeTree": ("ShaderNode", "FunctionNode"),
    "CompositorNodeTree": ("CompositorNode", "ShaderNode", "FunctionNode"),
    "GeometryNodeTree": ("GeometryNode", "FunctionNode", "ShaderNode"),
}


def _socket(coll, name, what="socket"):
    for s in coll:
        if s.identifier == name:
            return s
    live = [s for s in coll if getattr(s, "enabled", True)]
    for pool in (live, list(coll)):
        for s in pool:
            if s.name == name:
                return s
    norm = str(name).lower().replace("_", " ")
    for s in live:
        if s.name.lower() == norm or s.identifier.lower().replace("_", " ") == norm:
            return s
    names = sorted(set(s.name for s in live))
    close = _closest(str(name), names)
    raise KeyError("no %s %r%s; it has %s" % (what, name, " (did you mean %s?)" % " or ".join(close) if close else "", ", ".join(names)))


def _value(s, v):
    if isinstance(v, str) and v.startswith("#"):
        v = rgba(v)
    dv = getattr(s, "default_value", None)
    if hasattr(dv, "__len__") and not isinstance(dv, str) and isinstance(v, (tuple, list)) and len(v) != len(dv):
        v = tuple(v)[: len(dv)] + (1.0,) * max(0, len(dv) - len(v))
    s.default_value = v


class Node:
    """A node made by a graph builder: node["Color"] is its output socket, node.node the bpy node."""

    __slots__ = ("node",)

    def __init__(self, node):
        self.node = node

    def __getitem__(self, name):
        return _socket(self.node.outputs, name, "output")

    @property
    def out(self):
        return next(s for s in self.node.outputs if getattr(s, "enabled", True))


class Graph:
    """Builds a node tree from code: n("noise", scale=4) makes a node; values may be numbers,
    colours, other nodes or their sockets (which are linked)."""

    def __init__(self, tree):
        self.tree = tree

    def _type(self, kind):
        k = _NODE_ALIASES.get(kind, kind)
        for name in [k] + [p + k for p in _PREFIXES.get(self.tree.bl_idname, ("ShaderNode",))]:
            if hasattr(bpy.types, name):
                return name
        known = [t for t in dir(bpy.types) if t.startswith(_PREFIXES.get(self.tree.bl_idname, ("ShaderNode",)))]
        close = _closest(kind, [t.split("Node", 1)[-1] for t in known] + list(_NODE_ALIASES))
        raise KeyError("no node type %r%s" % (kind, "; did you mean %s?" % " or ".join(close) if close else ""))

    def __call__(self, kind, stops=None, **kw):
        node = self.tree.nodes.new(self._type(kind))
        names = {s.name.lower().replace(" ", "_") for s in node.inputs} | {s.identifier for s in node.inputs}
        later = {}
        for k, v in kw.items():
            prop = node.bl_rna.properties.get(k)
            if k not in names and prop is not None and not prop.is_readonly:
                if k == "image" and isinstance(v, str):
                    v = bpy.data.images.load(_here(v), check_existing=True)
                setattr(node, k, v)
            else:
                later[k] = v
        for k, v in later.items():
            self.feed(_socket(node.inputs, k, "input"), v)
        if stops:
            el = node.color_ramp.elements
            for i, (pos, col) in enumerate(stops):
                e = el[i] if i < len(el) else el.new(pos)
                e.position, e.color = pos, rgba(col)
        return Node(node)

    def feed(self, sock, v):
        if isinstance(v, Node):
            v = v.out
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, sock)
        else:
            _value(sock, v)
        return sock


def nodes(target, build):
    """Shading from code: build(n) returns the shader (or {"surface", "volume", "displacement"})."""
    if isinstance(target, bpy.types.World):
        idb, keep = target, "OUTPUT_WORLD"
        if idb.node_tree is None:
            idb.use_nodes = True
    else:
        idb, keep = _as_material(target), "OUTPUT_MATERIAL"
        if idb.node_tree is None:
            idb.use_nodes = True
    nt = idb.node_tree
    out = _clear(nt, keep)
    g = Graph(nt)
    res = build(g)
    res = res if isinstance(res, dict) else {"surface": res}
    for k, v in res.items():
        g.feed(out.inputs[k.title()], v)
    return idb


def osl(target, source, **inputs):
    """An OSL shader (source text, or a .osl file in film/) as the material's surface. Cycles only."""
    sc = _sc()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.shading_system = True

    def build(n):
        s = n("Script")
        s.node.mode = "INTERNAL"
        if source.strip().endswith(".osl") and "\n" not in source:
            s.node.mode, s.node.filepath = "EXTERNAL", _here(source)
        else:
            t = bpy.data.texts.new("osl")
            t.write(source)
            s.node.script = t
        for k, v in inputs.items():
            n.feed(_socket(s.node.inputs, k, "input"), v)
        return next(o for o in s.node.outputs if o.type == "SHADER")

    return nodes(target, build)


# ---------------------------------------------------------------------------------- geometry


def _mesh_object(bm, name, at, rotate, look_, smooth=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth is True:
        me.shade_smooth()
    ob = _link(bpy.data.objects.new(name, me))
    ob.location = at
    ob.rotation_euler = _rad(rotate)
    if look_ is not None:
        me.materials.append(look(look_) if isinstance(look_, str) else look_)
    return ob


def mesh(kind="cube", size=1.0, at=(0, 0, 0), rotate=(0, 0, 0), look=None, bevel=0.0, smooth=None, segments=48, name=None, **raw):
    """A primitive: cube, sphere, ico, cylinder, cone, plane, disc or torus. size: width or (x, y, z)."""
    bm = bmesh.new()
    if kind == "cube":
        bmesh.ops.create_cube(bm, size=1.0)
    elif kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=max(8, segments // 2), radius=0.5)
    elif kind == "ico":
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.5)
    elif kind in ("cylinder", "cone"):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=0.5, radius2=0.5 if kind == "cylinder" else 0.0, depth=1.0)
    elif kind == "plane":
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    elif kind == "disc":
        bmesh.ops.create_circle(bm, cap_ends=True, segments=segments, radius=0.5)
    elif kind == "torus":
        _torus(bm, segments)
    else:
        bm.free()
        raise ValueError("mesh kind %r: use cube, sphere, ico, cylinder, cone, plane, disc or torus" % kind)
    d = Vector((size, size, size)) if isinstance(size, (int, float)) else Vector(size)
    bmesh.ops.scale(bm, vec=d, verts=bm.verts)
    rounded = kind in ("sphere", "ico", "cylinder", "cone", "torus") if smooth is None else smooth
    if rounded:
        for f in bm.faces:
            f.smooth = kind not in ("cylinder", "cone") or abs(f.normal.z) < 0.99
    ob = _mesh_object(bm, name or kind.title(), at, rotate, None)
    if look is not None:
        ob.data.materials.append(globals()["look"](look) if isinstance(look, str) else look)
    if bevel:
        m = ob.modifiers.new("Bevel", "BEVEL")
        m.width, m.segments, m.limit_method = bevel, 3, "ANGLE"
    _raw([ob, ob.data], raw)
    return _made(ob)


def _torus(bm, segments, minor=0.12, ring=16):
    R, r = 0.5 - minor, minor
    rings = []
    for i in range(segments):
        a = 2 * math.pi * i / segments
        ring_v = []
        for j in range(ring):
            b = 2 * math.pi * j / ring
            ring_v.append(bm.verts.new(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b))))
        rings.append(ring_v)
    for i in range(segments):
        for j in range(ring):
            a, b = rings[i], rings[(i + 1) % segments]
            bm.faces.new((a[j], b[j], b[(j + 1) % ring], a[(j + 1) % ring]))


def lathe(profile, segments=64, at=(0, 0, 0), look=None, smooth=True, name="Lathe"):
    """Spin a profile [(radius, z), ...] (bottom to top) around Z: bottles, vases, pedestals."""
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        if r <= 1e-9:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments), z)) for i in range(segments)])
    for a, b in zip(rings, rings[1:]):
        for i in range(segments):
            if len(a) == 1 and len(b) == 1:
                continue
            if len(a) == 1:
                bm.faces.new((a[0], b[i], b[(i + 1) % segments]))
            elif len(b) == 1:
                bm.faces.new((a[i], a[(i + 1) % segments], b[0]))
            else:
                bm.faces.new((a[i], a[(i + 1) % segments], b[(i + 1) % segments], b[i]))
    for ring in (rings[0], rings[-1]):
        if len(ring) > 2:
            bm.faces.new(ring if ring is rings[-1] else list(reversed(ring)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = _mesh_object(bm, name, at, (0, 0, 0), None, smooth=smooth)
    if look is not None:
        ob.data.materials.append(globals()["look"](look) if isinstance(look, str) else look)
    return _made(ob)


def backdrop(color="#d8d8d8", width=16, depth=10, height=6, curve=2.0, look=None, name="Backdrop"):
    """A seamless studio backdrop (floor curving up into a wall behind +Y), floor at z=0."""
    bm = bmesh.new()
    prof = [(-depth / 2, 0.0), (depth / 2 - curve, 0.0)]
    prof += [(depth / 2 - curve + curve * math.sin(math.pi / 2 * i / 12), curve - curve * math.cos(math.pi / 2 * i / 12)) for i in range(1, 13)]
    prof.append((depth / 2, height))
    left = [bm.verts.new((-width / 2, y, z)) for y, z in prof]
    right = [bm.verts.new((width / 2, y, z)) for y, z in prof]
    for i in range(len(prof) - 1):
        f = bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = _mesh_object(bm, name, (0, 0, 0), (0, 0, 0), None)
    m = look or globals()["look"]("matte", color=color, name=name)
    ob.data.materials.append(globals()["look"](m) if isinstance(m, str) else m)
    return _made(ob)


def terrain(size=200, height=12, feature=40, detail=64, seed=1, flat=True, water=None, look=None, name="Terrain"):
    """Rolling ground `size` metres across with hills `height` high; flat=True is faceted (low poly).

    water= a z level adds a "Water" plane there."""
    off = Vector((seed * 17.3, seed * 31.7, seed * 7.1))
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=detail, y_segments=detail, size=size / 2)
    for v in bm.verts:
        p = Vector((v.co.x / feature, v.co.y / feature, 0)) + off
        v.co.z = height * (noise.fractal(p, 0.6, 2.0, 4) * 0.5)
    ob = _mesh_object(bm, name, (0, 0, 0), (0, 0, 0), None, smooth=not flat)
    m = look or globals()["look"]("matte", color="#4f7a3a", name=name)
    ob.data.materials.append(globals()["look"](m) if isinstance(m, str) else m)
    _made(ob)
    if water is not None:
        w = mesh("plane", size=(size, size, 1), at=(0, 0, water), look=globals()["look"]("wet", color="#1d3550", name="Water"), name="Water")
        CREATED[w.name] = CREATED.get(ob.name)
    return ob


def room(size=(6, 8, 3), look="#e8e4dc", floor="#6b4a30", openings=(), daylight=True, name="Room"):
    """An interior box centred on the origin, floor at z=0, normals inward.

    openings: [(wall, u, z, width, height)], wall "+x", "-x", "+y" or "-y", u along the wall from
    its middle, z the opening's centre height. daylight=True puts a soft sky light in each one."""
    W, D, H = size
    inwards = {"-y": Vector((0, 1, 0)), "+x": Vector((-1, 0, 0)), "+y": Vector((0, -1, 0)), "-x": Vector((1, 0, 0))}
    walls = {
        "-y": (Vector((-W / 2, -D / 2, 0)), Vector((1, 0, 0)), W),
        "+x": (Vector((W / 2, -D / 2, 0)), Vector((0, 1, 0)), D),
        "+y": (Vector((W / 2, D / 2, 0)), Vector((-1, 0, 0)), W),
        "-x": (Vector((-W / 2, D / 2, 0)), Vector((0, -1, 0)), D),
    }
    holes = {}
    for o in openings:
        wall, u, z, w, h = o
        if wall not in walls:
            raise ValueError("opening wall %r: use +x, -x, +y or -y" % (wall,))
        L = walls[wall][2]
        holes.setdefault(wall, []).append((L / 2 + u - w / 2, L / 2 + u + w / 2, z - h / 2, z + h / 2))
    bm = bmesh.new()
    for wall, (o, along, L) in walls.items():
        hs = holes.get(wall, [])
        us = sorted({0.0, L} | {x for hh in hs for x in hh[:2]})
        zs = sorted({0.0, H} | {x for hh in hs for x in hh[2:]})
        for u0, u1 in zip(us, us[1:]):
            for z0, z1 in zip(zs, zs[1:]):
                mu, mz = (u0 + u1) / 2, (z0 + z1) / 2
                if any(a < mu < b and c < mz < d for a, b, c, d in hs):
                    continue
                q = [o + along * u0 + Vector((0, 0, z0)), o + along * u1 + Vector((0, 0, z0)), o + along * u1 + Vector((0, 0, z1)), o + along * u0 + Vector((0, 0, z1))]
                f = bm.faces.new([bm.verts.new(p) for p in q])
                f.material_index = 0
    for z, mi in ((0.0, 1), (H, 0)):
        q = [(-W / 2, -D / 2, z), (W / 2, -D / 2, z), (W / 2, D / 2, z), (-W / 2, D / 2, z)]
        f = bm.faces.new([bm.verts.new(p) for p in (q if z == H else list(reversed(q)))])
        f.material_index = mi
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    # Faces face inward: walls were wound to face the room's middle; check against the centre.
    centre = Vector((0, 0, H / 2))
    for f in bm.faces:
        if f.normal.dot(centre - f.calc_center_median()) < 0:
            f.normal_flip()
    ob = _mesh_object(bm, name, (0, 0, 0), (0, 0, 0), None)
    lk = globals()["look"]
    ob.data.materials.append(lk("matte", color=look, name=name + " walls") if isinstance(look, str) and look.startswith("#") else (lk(look) if isinstance(look, str) else look))
    ob.data.materials.append(lk("matte", color=floor, name=name + " floor", roughness=0.5) if isinstance(floor, str) and floor.startswith("#") else (lk(floor) if isinstance(floor, str) else floor))
    sol = ob.modifiers.new("Walls", "SOLIDIFY")
    # Normals face inward, so -1 puts the thickness outside the room.
    sol.thickness, sol.offset = 0.15, -1.0
    _made(ob)
    if daylight:
        for o in openings:
            wall, u, z, w, h = o
            start, along, L = walls[wall]
            c = start + along * (L / 2 + u) + Vector((0, 0, z))
            inward = inwards[wall]
            Lt = light("area", at=tuple(c - inward * 0.2), aim=tuple(c + inward), power=150 * w * h, color="#dce8ff", name=name + " window")
            Lt.data.shape, Lt.data.size, Lt.data.size_y = "RECTANGLE", w, h
            CREATED[Lt.name] = CREATED.get(ob.name)
    return ob


def text(body, at=(0, 0, 1), size=1.0, depth=0.1, bevel=0.02, font=None, align="center", look=None, fit=None, face=None, name=None, **raw):
    """3D type standing upright, readable from -Y (or facing `face`). fit=0.6 scales it to 60% of the frame width."""
    cu = bpy.data.curves.new(name or "Text", type="FONT")
    cu.body = body
    cu.size = size
    cu.extrude = depth / 2
    cu.bevel_depth = bevel
    cu.bevel_resolution = 3
    cu.align_x = {"center": "CENTER", "left": "LEFT", "right": "RIGHT"}[align]
    cu.align_y = "CENTER"
    if font:
        cu.font = bpy.data.fonts.load(_here(font), check_existing=True)
    ob = _link(bpy.data.objects.new(name or "Text", cu))
    ob.location = at
    if face is not None:
        d = _v(face) - Vector(at)
        ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    else:
        ob.rotation_euler = _rad((90, 0, 0))
    if look is not None:
        cu.materials.append(globals()["look"](look) if isinstance(look, str) else look)
    if fit:
        cam = _sc().camera
        if cam is None:
            raise ValueError("text(fit=...) measures against the camera: call camera() first")
        bpy.context.view_layer.update()
        w = ob.dimensions.x
        fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        dist = (ob.matrix_world.translation - cam.matrix_world.translation).dot(fwd)
        if w > 1e-6 and dist > 0:
            k = fit * 2 * dist * _tan_half(cam)[0] / w
            cu.size *= k
            cu.extrude *= k
            cu.bevel_depth *= k
    _raw([ob, cu], raw)
    return _made(ob)


# ------------------------------------------------------------------------------ instancing


def _instances(sources, pts, scales, rots, name, picks=None):
    """One object holding len(pts) instances (geometry nodes). Each render evaluates them again (render.instance_costs)."""
    import numpy as np

    n = len(pts)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.asarray(pts, dtype=np.float32).ravel())
    a = me.attributes.new("scale", "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(scales, dtype=np.float32))
    r = me.attributes.new("rot", "FLOAT_VECTOR", "POINT")
    r.data.foreach_set("vector", np.asarray(rots, dtype=np.float32).ravel())
    ob = _link(bpy.data.objects.new(name, me))
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    iop = g.nodes.new("GeometryNodeInstanceOnPoints")
    if len(sources) == 1:
        src = g.nodes.new("GeometryNodeObjectInfo")
        src.inputs["Object"].default_value = sources[0]
        src.inputs["As Instance"].default_value = True
        g.links.new(src.outputs["Geometry"], iop.inputs["Instance"])
    else:
        coll = bpy.data.collections.new(name + " sources")
        for s in sources:
            coll.objects.link(s)
        src = g.nodes.new("GeometryNodeCollectionInfo")
        src.inputs["Collection"].default_value = coll
        src.inputs["Separate Children"].default_value = True
        src.inputs["Reset Children"].default_value = True
        g.links.new(src.outputs["Instances"], iop.inputs["Instance"])
        iop.inputs["Pick Instance"].default_value = True
        p = me.attributes.new("pick", "INT", "POINT")
        p.data.foreach_set("value", np.asarray(picks, dtype=np.int32))
        pk = g.nodes.new("GeometryNodeInputNamedAttribute")
        pk.data_type, pk.inputs["Name"].default_value = "INT", "pick"
        g.links.new(pk.outputs["Attribute"], iop.inputs["Instance Index"])
    for attr, kind, sock in (("scale", "FLOAT", "Scale"), ("rot", "FLOAT_VECTOR", "Rotation")):
        na = g.nodes.new("GeometryNodeInputNamedAttribute")
        na.data_type, na.inputs["Name"].default_value = kind, attr
        g.links.new(na.outputs["Attribute"], iop.inputs[sock])
    g.links.new(gi.outputs[0], iop.inputs["Points"])
    g.links.new(iop.outputs["Instances"], go.inputs[0])
    ob.modifiers.new(name, "NODES").node_group = g
    for s in sources:
        s.hide_render = True
        s.hide_set(True)
    return ob


def array(ob, count=5, step=(2, 0, 0), kind="line", radius=3.0, name=None):
    """Copies of `ob` in a line, a grid (count=(nx, ny[, nz])) or a circle of `radius`, centred."""
    ob = _obj(ob)
    pts, rots = [], []
    if kind == "circle":
        for i in range(count):
            a = 2 * math.pi * i / count
            pts.append((radius * math.cos(a), radius * math.sin(a), 0))
            rots.append((0, 0, a + math.pi / 2))
    elif kind in ("line", "grid"):
        dims = (count, 1, 1) if isinstance(count, int) else tuple(count) + (1,) * (3 - len(count))
        st = Vector(step) if kind == "line" else Vector(tuple(step) + (0,) * (3 - len(step)))
        for i in range(dims[0]):
            for j in range(dims[1]):
                for k in range(dims[2]):
                    if kind == "line":
                        p = st * (i - (dims[0] - 1) / 2)
                    else:
                        p = Vector((st.x * (i - (dims[0] - 1) / 2), st.y * (j - (dims[1] - 1) / 2), st.z * (k - (dims[2] - 1) / 2)))
                    pts.append(tuple(p))
                    rots.append((0, 0, 0))
    else:
        raise ValueError("array kind %r: use line, grid or circle" % kind)
    base = ob.location.copy()
    pts = [tuple(Vector(p) + base) for p in pts]
    out = _instances([ob], pts, [1.0] * len(pts), rots, name or ob.name + " array")
    return _made(out)


def _surface_points(target, count, rng, where):
    import numpy as np

    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = target.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    mw = ev.matrix_world
    v = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    v = (np.c_[v, np.ones(len(v))] @ np.array(mw).T)[:, :3]
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    ev.to_mesh_clear()
    tri = tri.reshape(-1, 3)
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    cr = np.cross(b - a, c - a)
    area = np.linalg.norm(cr, axis=1) / 2
    nrm = cr / np.maximum(area[:, None] * 2, 1e-12)
    pts, nrms = [], []
    tries = 0
    while len(pts) < count and tries < 20:
        tries += 1
        want = (count - len(pts)) * (2 if where else 1)
        idx = rng.choice(len(tri), size=want, p=area / area.sum())
        u, w = rng.random(want), rng.random(want)
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        p = a[idx] + (b[idx] - a[idx]) * u[:, None] + (c[idx] - a[idx]) * w[:, None]
        for q, nn in zip(p, nrm[idx]):
            if where is None or where(*q):
                pts.append(q)
                nrms.append(nn)
                if len(pts) == count:
                    break
    return pts, nrms


def scatter(ob, count=100, on=None, area=(10, 10), points=None, scale=(0.8, 1.2), rotate=True, align=False, where=None, seed=1, name=None):
    """Many copies of `ob` (or a list, picked at random) as instances: on a mesh's surface, in an
    area (w, d[, h]) around the origin, or at `points`. One object; every render evaluates it again, at a
    cost that follows count times the copied faces (2,000,000 copies of a 1,280-face mesh: 14 s a render)."""
    import numpy as np

    sources = [_obj(o) for o in (ob if isinstance(ob, (list, tuple)) else [ob])]
    rng = np.random.default_rng(seed)
    nrms = None
    if points is not None:
        pts = [tuple(p) for p in points]
    elif on is not None:
        pts, nrms = _surface_points(_obj(on), count, rng, where)
    else:
        w, d = area[0], area[1]
        h = area[2] if len(area) > 2 else 0.0
        raw = np.c_[(rng.random(count * 3) - 0.5) * w, (rng.random(count * 3) - 0.5) * d, (rng.random(count * 3) - 0.5) * h]
        pts = [tuple(p) for p in raw if where is None or where(*p)][:count]
    n = len(pts)
    lo, hi = (scale, scale) if isinstance(scale, (int, float)) else scale
    scales = rng.uniform(lo, hi, n)
    rots = np.zeros((n, 3))
    if rotate == "all":
        rots = rng.uniform(0, 2 * math.pi, (n, 3))
    elif rotate:
        rots[:, 2] = rng.uniform(0, 2 * math.pi, n)
    if align and nrms is not None:
        for i, nn in enumerate(nrms):
            e = Vector(nn).to_track_quat("Z", "Y").to_euler()
            rots[i] = (e.x, e.y, e.z + rots[i, 2])
    picks = rng.integers(0, len(sources), n) if len(sources) > 1 else None
    out = _instances(sources, pts, scales, rots, name or sources[0].name + " scatter", picks)
    return _made(out)


# ------------------------------------------------------------------------------------ animation


def _fcurves(idb, path=None):
    ad = getattr(idb, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    fcs = []
    try:
        from bpy_extras import anim_utils

        cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
        fcs = list(cb.fcurves) if cb else []
    except Exception:  # noqa: BLE001 - older actions
        fcs = list(getattr(ad.action, "fcurves", []) or [])
    return [fc for fc in fcs if path is None or fc.data_path == path]


def _resolve(ob, path):
    path = {"rotation": "rotation_euler", "position": "location"}.get(path, path)
    base = ob
    if path.startswith("data."):
        base, path = ob.data, path[5:]
    if "." in path or "[" in path:
        head, prop = path.rsplit(".", 1)
        owner = base.path_resolve(head)
    else:
        owner, prop = base, path
    if not hasattr(owner, prop):
        close = _closest(prop, [p.identifier for p in owner.bl_rna.properties])
        raise AttributeError("%s has no %r%s" % (type(owner).__name__, prop, "; did you mean %s?" % " or ".join(close) if close else ""))
    return owner, prop


def key(ob, path, keys, ease="smooth", loop=False):
    """Keyframes {frame: value} on `path`: location, rotation (degrees), scale, or any property path
    such as "data.energy" or "data.lens". ease: smooth, linear, constant, in, out, in-out, bounce."""
    ob = _obj(ob) if isinstance(ob, str) else ob
    if ease not in EASE:
        raise ValueError("ease %r: use %s" % (ease, ", ".join(EASE)))
    owner, prop = _resolve(ob, path)
    deg = prop == "rotation_euler"
    for f, v in sorted(keys.items()):
        if deg:
            v = [math.radians(a) for a in v]
        elif isinstance(v, str) and v.startswith("#"):
            v = rgba(v)[: len(getattr(owner, prop))]
        setattr(owner, prop, v)
        owner.keyframe_insert(prop, frame=_sf(f))
    interp, easing = EASE[ease]
    for fc in _fcurves(owner.id_data, owner.path_from_id(prop)):
        for kp in fc.keyframe_points:
            kp.interpolation = interp
            if easing:
                kp.easing = easing
        if loop and not any(m.type == "CYCLES" for m in fc.modifiers):
            fc.modifiers.new("CYCLES")
    return ob


def spin(ob, turns=1.0, axis="z", frames=None, start=0):
    """Turn `ob` `turns` times about its own axis over `frames` (default: the shot) at an even speed; seamless."""
    ob = _obj(ob)
    sc = _sc()
    n = frames if frames is not None else sc.frame_end - sc.frame_start + 1
    i = "xyz".index(axis.lower())
    a0 = list(ob.rotation_euler)
    a1 = list(a0)
    a0[i] = math.radians(start)
    a1[i] = math.radians(start + 360.0 * turns)
    ob.rotation_euler = a0
    ob.keyframe_insert("rotation_euler", index=i, frame=_sf(0))
    ob.rotation_euler = a1
    ob.keyframe_insert("rotation_euler", index=i, frame=_sf(n))
    for fc in _fcurves(ob, "rotation_euler"):
        if fc.array_index == i:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.extrapolation = "LINEAR"
    ob.rotation_euler = a0
    return ob


# ------------------------------------------------------------------------------- film and lens


_GRADES = {
    "teal-orange": {"lift": (0.93, 1.0, 1.07), "gamma": (1.0, 1.0, 1.02), "gain": (1.08, 1.0, 0.9)},
    "warm": {"lift": (1.02, 1.0, 0.97), "gamma": (1.0, 1.0, 1.0), "gain": (1.08, 1.02, 0.92)},
    "cool": {"lift": (0.97, 1.0, 1.04), "gamma": (1.0, 1.0, 1.0), "gain": (0.93, 1.0, 1.08)},
}
_VIEW_LOOKS = {"punchy": "AgX - Punchy", "high-contrast": "AgX - High Contrast", "low-contrast": "AgX - Low Contrast", "greyscale": "AgX - Greyscale"}


def film(view="AgX", look=None, exposure=0.0, grade=None, bloom=0.0, vignette=0.0, aberration=0.0, distortion=0.0, build=None):
    """The film response: view transform and look, exposure (stops), a grade (teal-orange, warm, cool or
    {lift, gamma, gain} colours), bloom, vignette, chromatic aberration and lens distortion (0 to 1).

    build(n, image) is a hook: compositor nodes from code, returning the new image."""
    sc = _sc()
    vs = sc.view_settings
    vs.view_transform = view
    vs.look = _VIEW_LOOKS.get(look, look) if look else "None"
    vs.exposure = exposure
    if isinstance(grade, str) and grade not in _GRADES:
        raise ValueError("grade %r: use %s, or {lift, gamma, gain}" % (grade, ", ".join(_GRADES)))
    st = json.loads(sc.get("montage_film", "{}"))
    st["film"] = {"grade": grade, "bloom": bloom, "vignette": vignette, "aberration": aberration, "distortion": distortion}
    sc["montage_film"] = json.dumps(st)
    if build is not None:
        _HOOKS["film"] = build
    else:
        _HOOKS.pop("film", None)
    _build_film(sc)
    return sc


def _build_film(sc):
    st = json.loads(sc.get("montage_film", "{}"))
    fg, f = st.get("fog"), st.get("film", {})
    hook = _HOOKS.get("film")
    old = bpy.data.node_groups.get("Montage film")
    if old is not None:
        bpy.data.node_groups.remove(old)
    if not (fg or hook or any(f.get(k) for k in ("grade", "bloom", "vignette", "aberration", "distortion"))):
        sc.compositing_node_group = None
        return
    t = bpy.data.node_groups.new("Montage film", "CompositorNodeTree")
    t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    n = Graph(t)
    if fg:
        # Before the Render Layers node is made, so it has a Mist output.
        sc.view_layers[0].use_pass_mist = True
    rl = n("RLayers")
    img = rl["Image"]
    if fg:
        amt = n("Math", operation="MULTIPLY")
        n.feed(amt.node.inputs[0], rl["Mist"])
        amt.node.inputs[1].default_value = fg["amount"]
        img = n("Mix", data_type="RGBA", Factor_Float=amt, A_Color=img, B_Color=tuple(fg["color"]))["Result_Color"]
    g = f.get("grade")
    if g:
        g = _GRADES.get(g, g) if isinstance(g, str) else g
        cb = n("ColorBalance", Image=img)
        for part in ("lift", "gamma", "gain"):
            if part in g:
                v = g[part]
                n.feed(_socket(cb.node.inputs, "Color " + part.title()), rgba(v) if isinstance(v, str) else tuple(v) + (1.0,))
        img = cb["Image"]
    if f.get("bloom"):
        gl = n("Glare", Image=img, Type="Bloom", Strength=min(1.0, float(f["bloom"])), Threshold=0.8, Size=0.6)
        img = gl["Image"]
    if f.get("aberration") or f.get("distortion"):
        img = n("Lensdist", Image=img, Distortion=float(f.get("distortion") or 0) * 0.3, Dispersion=float(f.get("aberration") or 0) * 0.2)["Image"]
    if f.get("vignette"):
        # Darken by distance from the centre in normalised image coordinates (0 to 1 from the
        # bottom left, measured), so the vignette looks the same at every preset's resolution.
        coords = n("ImageCoordinates", Image=img)
        centred = n("VectorMath", operation="SUBTRACT", Vector=coords["Normalized"], Vector_001=(0.5, 0.5, 0.0))
        dist = n("VectorMath", operation="LENGTH", Vector=centred)
        ramp = n("MapRange", interpolation_type="SMOOTHSTEP", Value=dist["Value"], From_Min=0.28, From_Max=0.72)
        dark = n("Math", operation="MULTIPLY", Value=ramp["Result"], Value_001=float(f["vignette"]))
        keep = n("Math", operation="SUBTRACT", Value=1.0, Value_001=dark)
        img = n("Mix", data_type="RGBA", blend_type="MULTIPLY", Factor_Float=1.0, A_Color=img, B_Color=keep)["Result_Color"]
    if hook:
        res = hook(n, img)
        img = res.out if isinstance(res, Node) else res
    out = t.nodes.new("NodeGroupOutput")
    t.links.new(img, out.inputs[0])
    sc.compositing_node_group = t


def lens(cam=None, kind="fisheye", fov=180, source=None, **inputs):
    """Projection: fisheye or equirect (Cycles panoramic), ortho (fov = width in metres), or osl
    (a camera shader: source text or a .osl file, inputs by name). All but ortho need Cycles."""
    sc = _sc()
    cam = _obj(cam) if cam is not None else sc.camera
    if cam is None:
        raise ValueError("lens() needs a camera: call camera() first")
    d = cam.data
    if kind == "ortho":
        d.type, d.ortho_scale = "ORTHO", fov
        return cam
    sc.render.engine = "CYCLES"
    if kind == "fisheye":
        d.type, d.panorama_type, d.fisheye_fov = "PANO", "FISHEYE_EQUISOLID", math.radians(fov)
    elif kind == "equirect":
        d.type, d.panorama_type = "PANO", "EQUIRECTANGULAR"
    elif kind == "osl":
        if not source:
            raise ValueError("lens(kind='osl') needs source: OSL camera shader text or a .osl file")
        sc.cycles.device = "CPU"
        sc.cycles.shading_system = True
        d.type = "CUSTOM"
        if source.strip().endswith(".osl") and "\n" not in source:
            d.custom_mode, d.custom_filepath = "EXTERNAL", _here(source)
        else:
            t = bpy.data.texts.new("camera.osl")
            t.write(source)
            d.custom_mode, d.custom_shader = "INTERNAL", t
        # The shader's parameters are keys of cycles_custom (filled in when the shader is set).
        params = d.cycles_custom
        for k, v in inputs.items():
            if k not in params.keys():
                raise KeyError("camera shader has no input %r; it has %s" % (k, ", ".join(params.keys()) or "none"))
            params[k] = v
    else:
        raise ValueError("lens kind %r: use fisheye, equirect, ortho or osl" % kind)
    return cam


def on_frame(fn):
    """Run fn(scene, frame) before every frame is drawn (film frames), and once now: per-frame code."""
    sc = _sc()

    def handler(scene, *_a):
        fn(scene, scene.frame_current - scene.frame_start)

    bpy.app.handlers.frame_change_pre.append(handler)
    fn(sc, sc.frame_current - sc.frame_start)
    return handler
