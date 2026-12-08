# SPDX-License-Identifier: GPL-3.0-or-later
"""Held frames: when a range may copy the frame before instead of rendering a frame again.

A range renders one call per frame. A film that holds still for a stretch (a title card, a pause in
its animation) asks Blender to draw the same picture again on each of those frames. The runner copies
the frame before instead, but only where it can prove, from the scene alone and before anything
renders, that the two frames draw exactly the same image:

- the engine is Cycles, whose image depends on the scene and its seed alone, and the seed is not
  animated (use_animated_seed off); EEVEE and Workbench are never held (their GPU state changes after
  a process's first render, render.gpu_ready);
- nothing renders between frames: no motion blur, no burned-in stamp, no Freestyle, no compositor, no
  sequencer, no stereo, and no time remapping;
- nothing of the film's runs around a frame: no handler on any list a render runs (by object
  identity, as loop.refusals), no driver function, no timer;
- nothing changes by itself from frame to frame: no driver, no NLA, no simulation, particles or rigid
  body, no movie or image sequence, cache file or volume sequence, no grease pencil, no time-dependent
  modifier, constraint or node, no Noise texture; modifiers and constraints are allowed by name, so
  one this module does not know refuses;
- every F-curve of every data-block evaluates to the same value at both frames.

Any doubt (a reason above, a property that cannot be read, an F-curve that raises) renders the frame.
Nothing here sets a frame or evaluates the scene.
"""
import os

ENGINES = ("CYCLES",)
# Object types whose look depends on their data and transform alone.
OBJECT_TYPES = frozenset(("MESH", "CURVE", "SURFACE", "META", "FONT", "EMPTY", "LIGHT", "CAMERA", "LIGHT_PROBE", "ARMATURE", "LATTICE", "SPEAKER", "VOLUME", "CURVES", "POINTCLOUD"))
# Modifiers that compute the same geometry from the same inputs (no time, no cache, no history).
MODIFIERS = frozenset(
    (
        "ARMATURE", "ARRAY", "BEVEL", "BOOLEAN", "CAST", "CORRECTIVE_SMOOTH", "CURVE", "DATA_TRANSFER", "DECIMATE", "DISPLACE",
        "EDGE_SPLIT", "HOOK", "LAPLACIANDEFORM", "LAPLACIANSMOOTH", "LATTICE", "MASK", "MESH_DEFORM", "MIRROR", "MULTIRES",
        "NODES", "NORMAL_EDIT", "REMESH", "SCREW", "SHRINKWRAP", "SIMPLE_DEFORM", "SKIN", "SMOOTH", "SOLIDIFY", "SUBSURF",
        "SURFACE_DEFORM", "TRIANGULATE", "UV_PROJECT", "UV_WARP", "VERTEX_WEIGHT_EDIT", "VERTEX_WEIGHT_MIX",
        "VERTEX_WEIGHT_PROXIMITY", "VOLUME_DISPLACE", "VOLUME_TO_MESH", "MESH_TO_VOLUME", "WARP", "WEIGHTED_NORMAL", "WELD",
        "WIREFRAME",
    )
)
# Constraints that follow their targets only (no path time, no clip, no cache, no action).
CONSTRAINTS = frozenset(
    (
        "ARMATURE", "CHILD_OF", "CLAMP_TO", "COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE", "COPY_TRANSFORMS", "DAMPED_TRACK",
        "FLOOR", "IK", "LIMIT_DISTANCE", "LIMIT_LOCATION", "LIMIT_ROTATION", "LIMIT_SCALE", "LOCKED_TRACK", "MAINTAIN_VOLUME",
        "PIVOT", "SHRINKWRAP", "SPLINE_IK", "STRETCH_TO", "TRACK_TO", "TRANSFORM",
    )
)
# Nodes that read the time, step from the frames before, or run code Montage cannot read.
TIME_NODES = frozenset(
    (
        "GeometryNodeInputSceneTime", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput", "GeometryNodeBake",
        "ShaderNodeScript", "ShaderNodeTexPointDensity", "CompositorNodeTime", "CompositorNodeMovieClip",
        "CompositorNodeMovieDistortion", "CompositorNodeStabilize", "CompositorNodeTrackPos", "CompositorNodeKeyingScreen",
    )
)
# bpy.data members that are not collections of data-blocks a render reads.
SKIP_DATA = frozenset(("bl_rna", "rna_type", "filepath", "version", "is_dirty", "is_saved", "use_autopack", "window_managers", "screens", "workspaces", "libraries", "user_map", "file_path_map", "batch_remove", "orphans_purge", "temp_data", "objects_ids"))


# Scene settings whose F-curves change whether or how frames depend on each other or on render state.
RENDER_CURVE_PREFIXES = (
    "cycles.use_animated_seed",
    "render.engine",
    "render.use_motion_blur",
    "render.use_stamp",
    "render.use_freestyle",
    "render.use_multiview",
    "render.frame_map_",
    "render.use_compositing",
    "render.use_sequencer",
    "use_nodes",
    "rigidbody_world.",
)


class Doubt(Exception):
    """A reason the range renders every frame."""


def _need(ok, reason):
    if not ok:
        raise Doubt(reason)


def _collections(data):
    """Every collection of data-blocks in bpy.data (meshes, materials, node groups, ...), by name."""
    out = []
    for name in sorted(dir(data)):
        if name.startswith("_") or name in SKIP_DATA:
            continue
        value = getattr(data, name, None)
        if value is None or callable(value) or isinstance(value, (str, bytes, int, float)):
            continue
        if hasattr(value, "__iter__") and hasattr(value, "__len__"):
            out.append((name, value))
    return out


def _animation(idb, curves, kind=None):
    """Collect `idb`'s F-curves into `curves`; refuse drivers, NLA, F-curves that generate a value from nothing, and animated render/path flags."""
    ad = getattr(idb, "animation_data", None)
    if ad is None:
        return
    _need(not len(getattr(ad, "drivers", ())), "driver")
    _need(not len(getattr(ad, "nla_tracks", ())) and not getattr(ad, "use_tweak_mode", False), "nla")
    action = getattr(ad, "action", None)
    if action is None:
        return
    for fc in _fcurves(action):
        # A curve with modifiers and no keys starts from the property's own value, which evaluate() does not see.
        _need(len(getattr(fc, "keyframe_points", ())) or not len(getattr(fc, "modifiers", ())), "generator")
        dp = getattr(fc, "data_path", "") or ""
        if kind == "scenes":
            _need(not any(dp == p or dp.startswith(p) for p in RENDER_CURVE_PREFIXES), "animated_render_setting")
        elif kind == "curves":
            _need(dp != "use_path", "path")
        elif kind == "shape_keys":
            _need(dp != "use_relative", "shape_key_absolute")
        curves.append(fc)


def _fcurves(action):
    """An action's F-curves, for layered (slotted) actions as well as the older flat ones (render._fcurves)."""
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def _nodes(tree, seen):
    if tree is None or id(tree) in seen:
        return
    seen.add(id(tree))
    for n in getattr(tree, "nodes", ()):
        _need(getattr(n, "bl_idname", "") not in TIME_NODES, "node")
        _nodes(getattr(n, "node_tree", None), seen)


def _object(ob):
    _need(getattr(ob, "type", "") in OBJECT_TYPES, "object_type")
    _need(getattr(ob, "rigid_body", None) is None and getattr(ob, "rigid_body_constraint", None) is None, "rigid_body")
    for m in getattr(ob, "modifiers", ()):
        _need(m.type in MODIFIERS, "modifier")
    _need(not len(getattr(ob, "particle_systems", ())), "particles")
    for c in getattr(ob, "constraints", ()):
        _need(c.type in CONSTRAINTS, "constraint")
    pose = getattr(ob, "pose", None)
    if pose is not None:
        _need(getattr(pose, "ik_solver", "LEGACY") != "ITASC", "itasc")
        for bone in pose.bones:
            for c in bone.constraints:
                _need(c.type in CONSTRAINTS, "constraint")
    parent = getattr(ob, "parent", None)
    # A child of a curve with path animation follows the path over time with no F-curve of its own.
    if parent is not None and getattr(parent, "type", "") == "CURVE":
        _need(not getattr(getattr(parent, "data", None), "use_path", False), "path")
    if getattr(ob, "type", "") == "VOLUME":
        _need(not getattr(getattr(ob, "data", None), "is_sequence", False), "volume_sequence")


def _data_block(kind, idb):
    """What a data-block of `kind` (its bpy.data collection's name) must not be."""
    if kind == "images":
        _need(getattr(idb, "source", "FILE") not in ("MOVIE", "SEQUENCE"), "image_sequence")
    elif kind == "textures":
        # Blender's Noise texture draws new noise on every evaluation.
        _need(getattr(idb, "type", "") != "NOISE", "noise_texture")
    elif kind == "cache_files":
        raise Doubt("cache_file")
    elif kind == "volumes":
        _need(not getattr(idb, "is_sequence", False), "volume_sequence")
    elif kind == "shape_keys":
        _need(getattr(idb, "use_relative", True), "shape_key_absolute")
    elif kind == "objects":
        _object(idb)


def _compositor_nodes(scene):
    """The compositor's nodes: Blender 5's compositing_node_group, or the older scene.node_tree when use_nodes is on."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is None and getattr(scene, "use_nodes", False):
        tree = getattr(scene, "node_tree", None)
    return len(tree.nodes) if tree is not None else 0


def _strips(scene):
    seq = getattr(scene, "sequence_editor", None)
    if seq is None:
        return 0
    strips = getattr(seq, "strips_all", None)
    if strips is None:
        strips = getattr(seq, "sequences_all", ())
    return len(strips)


def _render(scene):
    r = scene.render
    _need(r.engine in ENGINES, "engine")
    _need(not getattr(scene.cycles, "use_animated_seed", True), "animated_seed")
    _need(not r.use_motion_blur, "motion_blur")
    _need(not getattr(r, "use_stamp", False), "stamp")
    _need(not getattr(r, "use_freestyle", False), "freestyle")
    _need(not getattr(r, "use_multiview", False), "multiview")
    _need(getattr(r, "frame_map_old", 100) == getattr(r, "frame_map_new", 100), "time_remap")
    _need(not getattr(r, "use_compositing", True) or not _compositor_nodes(scene), "compositor")
    _need(not getattr(r, "use_sequencer", True) or not _strips(scene), "sequencer")
    _need(not any(getattr(m, "camera", None) is not None for m in getattr(scene, "timeline_markers", ())), "camera_markers")
    rbw = getattr(scene, "rigidbody_world", None)
    _need(rbw is None or not getattr(rbw, "enabled", False), "rigid_body")


def _film_code(handlers, runners, quiet, namespace, timers):
    """Refuse any object on a list a render runs that is not Blender's or the runner's, and any driver function or timer."""
    for name in sorted(dir(handlers)):
        if name.startswith("_") or name in quiet:
            continue
        lst = getattr(handlers, name, None)
        if not isinstance(lst, list):
            continue
        own = runners.get(name, ())
        _need(all(any(fn is x for x in own) for fn in lst), "handler")
    _need(not namespace, "driver_namespace")
    _need(not timers, "timer")


def scan(scene, data, handlers, runners, quiet=(), namespace=None, timers=()):
    """(reason, curves): why the range renders every frame (None when it may hold), and every F-curve of the file."""
    curves = []
    try:
        if os.environ.get("MONTAGE_BLENDER_HOLD", "").strip() == "0":
            raise Doubt("off")
        _render(scene)
        _film_code(handlers, runners, quiet, namespace, timers)
        seen = set()
        scene_checked = False
        for kind, blocks in _collections(data):
            for idb in blocks:
                _data_block(kind, idb)
                _animation(idb, curves, kind)
                if kind == "scenes" and (idb is scene or idb == scene):
                    scene_checked = True
                tree = getattr(idb, "node_tree", None)
                if tree is not None:
                    _animation(tree, curves)
                _nodes(tree, seen)
                if kind == "node_groups":
                    _nodes(idb, seen)
        if not scene_checked:
            _animation(scene, curves, "scenes")
    except Doubt as d:
        return str(d), []
    except Exception as e:  # noqa: BLE001 - anything unread is a doubt
        return "unread: %s: %s" % (type(e).__name__, e), []
    return None, curves


class Holds:
    """For one range: whether scene frame `f` draws exactly what scene frame `f - 1` drew (`same`)."""

    def __init__(self, reason, curves):
        self.reason = reason
        self._curves = curves
        self._last = None

    @classmethod
    def of(cls, scene, data, handlers, runners, quiet=(), namespace=None, timers=()):
        return cls(*scan(scene, data, handlers, runners, quiet, namespace, timers))

    def _values(self, frame):
        if self._last is not None and self._last[0] == frame:
            return self._last[1]
        values = [fc.evaluate(frame) for fc in self._curves]
        self._last = (frame, values)
        return values

    def same(self, before, frame):
        if self.reason is not None:
            return False
        try:
            a = self._values(float(before))
            b = self._values(float(frame))
        except Exception:  # noqa: BLE001 - a curve that cannot be evaluated renders the frame
            return False
        # Exact equality: a value that moved by one ulp still renders. NaN never equals itself, so it renders too.
        return all(x == y for x, y in zip(a, b)) and len(a) == len(b)
