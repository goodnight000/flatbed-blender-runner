# SPDX-License-Identifier: GPL-3.0-or-later
"""Presets, applied around a render and restored in `finally`, and the render itself.

fast:   EEVEE, 480 px wide, 4 samples, JPEG
layout: Workbench, half size, JPEG; for framing and blocking, not for judging materials or light
draft:  EEVEE, half size, 16 samples, JPEG
cycles: Cycles, half size, 16 adaptive samples, denoised, light paths capped, on the GPU (Metal,
        OptiX, CUDA, HIP) unless the scene needs OSL; JPEG. For light EEVEE cannot draw: surfaces
        that emit light onto others, OSL, panoramic and OSL cameras.
final:  the script's own engine, samples and size, PNG

Drafts (fast, layout, draft, cycles) render Subdivision and Multires at viewport levels, then, while the
estimated evaluation is still over budget, drop the costliest objects' subdivision to 0. Every
object changed is reported. Measured on Blender 5.2: 150 spheres with Subdivision level 1 cost
about 9 s of evaluation per render; the cost follows each object's base faces times its level.
"""
import json
import os
import time

import bpy

DRAFTS = ("fast", "layout", "draft", "cycles")
PRESETS = DRAFTS + ("final",)
# The cycles tier's caps; a script's own lower settings are kept. Measured on the moonlit fixture
# (an emitting, textured moon lighting terrain; M3 Pro, Blender 5.2.1, warm frames): Metal with OIDN
# on the GPU and persistent data, 217 ms at 640x360 and 226 ms at 960x540; on the CPU 583 and
# 1,876 ms; on Metal without persistent data 512 and 951 ms. 16 samples at threshold 0.1 is 48 to
# 54 dB from 512 samples on the hill; 32 samples gains 2 dB for 1 to 1.5 times the time.
CYCLES_DRAFT = {
    "samples": 16,
    "max_bounces": 3,
    "diffuse_bounces": 2,
    "glossy_bounces": 2,
    "transmission_bounces": 4,
    "transparent_max_bounces": 4,
    "volume_bounces": 0,
}
CYCLES_THRESHOLD = 0.1
# Persistent data stays on after a cycles still, so the next one reuses the scene's GPU data instead
# of building it again (217 against 512 ms a frame on Metal). "persistent" holds the script's own
# value while it is on; every other preset puts that value back before it renders, so a final is
# the script's own render. load() clears it (a new scene has nothing to reuse).
KEPT = {"persistent": None}
# Seconds per base face per subdivision level, measured on an M3 Pro (Blender 5.2.2): 31 to 65 us.
FACE_LEVEL_S = 50e-6
# Each subdivided object left costs its own evaluation on every draft (about 55 ms for a
# 1,152-face sphere at level 1); 0.15 s leaves the lightest two of 150 such spheres, and drafts
# measured p50 254 ms at load 30 to 50, against 421 to 533 ms with 0.3 s.
DRAFT_BUDGET_S = 0.15


def _property_is_set(obj, attr):
    """Whether an RNA property was explicitly assigned (not left at Blender's default).
    Returns True when the object cannot answer, so we never override a film's choice on a guess."""
    fn = getattr(obj, "is_property_set", None)
    if fn is None:
        return True
    try:
        return bool(fn(attr))
    except TypeError:
        return True


class Saver:
    """Records every attribute it changes and puts them back, newest first. An attribute set again
    (a range's output path, once per frame) keeps its one record of the value from before the first
    set, so a long range does not grow the list and restore still puts the original back."""

    def __init__(self):
        self.items = []
        self._recorded = set()

    def _seen(self, obj, attr):
        try:
            return (obj, attr) in self._recorded
        except TypeError:  # an unhashable stand-in (tests): look it up by identity
            return any(o is obj and a == attr for o, a, _old, _set in self.items)

    def _remember(self, obj, attr):
        try:
            self._recorded.add((obj, attr))
        except TypeError:
            pass

    def set(self, obj, attr, value):
        old = getattr(obj, attr)
        if old == value:
            return False
        if not self._seen(obj, attr):
            self.items.append((obj, attr, old.copy() if hasattr(old, "copy") else old, _property_is_set(obj, attr)))
            self._remember(obj, attr)
        setattr(obj, attr, value)
        return True

    def restore(self):
        self._recorded.clear()
        while self.items:
            obj, attr, old, was_set = self.items.pop()
            try:
                if not was_set and hasattr(obj, "property_unset"):
                    obj.property_unset(attr)
                else:
                    setattr(obj, attr, old)
            except Exception:  # noqa: BLE001 - restore everything we can
                pass


def subdivision_costs(scene):
    """Each Subdivision or Multires modifier that renders, with its estimated evaluation cost."""
    out = []
    for ob in scene.objects:
        if ob.type != "MESH" or ob.hide_render or ob.data is None:
            continue
        faces = len(ob.data.polygons)
        for m in ob.modifiers:
            if not m.show_render or m.type not in ("SUBSURF", "MULTIRES"):
                continue
            level = m.render_levels
            out.append({"object": ob, "modifier": m, "faces": faces, "level": level, "viewport": m.levels, "seconds": FACE_LEVEL_S * faces * level})
            faces *= 4**level
    return out


def heaviest(scene, n=5):
    items = sorted(subdivision_costs(scene), key=lambda c: -c["seconds"])
    return [
        {"object": c["object"].name, "modifier": c["modifier"].name, "type": c["modifier"].type, "renderLevels": c["level"], "baseFaces": c["faces"], "estimatedSeconds": round(c["seconds"], 3)}
        for c in items[:n]
        if c["seconds"] > 0
    ]


def instance_costs(scene, n=3):
    """Objects whose geometry nodes put copies of a mesh on points (scatter, array): each one's
    point count and the faces of what it copies. A render evaluates them again every time, and its
    cost follows points times faces (blender-5: 2,000,000 copies of a 1,280-face pebble rendered in
    14 s at 480 x 270, 200,000 in 1.6 s; Blender 5.3, M3 Pro at load 45). Drafts do not cap them."""
    out = []
    for ob in scene.objects:
        if ob.type != "MESH" or ob.hide_render or ob.data is None:
            continue
        for m in ob.modifiers:
            if m.type != "NODES" or not m.show_render or m.node_group is None:
                continue
            faces = 0
            for node in m.node_group.nodes:
                src = None
                if node.type == "OBJECT_INFO":
                    src = node.inputs["Object"].default_value
                    srcs = [src] if src is not None else []
                elif node.type == "COLLECTION_INFO":
                    coll = node.inputs["Collection"].default_value
                    srcs = list(coll.objects) if coll is not None else []
                else:
                    continue
                for o in srcs:
                    if o.type == "MESH" and o.data is not None:
                        faces = max(faces, len(o.data.polygons))
            out.append({"object": ob.name, "points": len(ob.data.vertices), "sourceFaces": faces})
            break
    out.sort(key=lambda c: -(c["points"] * max(1, c["sourceFaces"])))
    return out[:n]


def slow_evaluation(evaluate, preset, heavy, copies, frame):
    """The finding for a render that spent over a second evaluating the scene: what it evaluated,
    as rendered (subdivision levels after the preset's caps, and copies made by geometry nodes), so
    it never blames subdivision a draft already capped (blender-5)."""
    parts = ["%s (%s level %d in this render)" % (x["object"], x["type"].title(), x["renderLevels"]) for x in heavy]
    many = [c for c in copies if c["points"] >= 10000]
    parts += ["%s (%s copies%s)" % (c["object"], format(c["points"], ","), " of %s faces each" % format(c["sourceFaces"], ",") if c["sourceFaces"] else "") for c in many]
    what = ("it evaluated " + ", ".join(parts)) if parts else "Montage found no subdivision or large scatter to name"
    if not parts:
        hint = "Look at the scene's other modifiers and geometry nodes; describe lists its objects."
    elif many and not heavy:
        hint = "Every render evaluates the copies again and drafts do not cap them: lower scatter's count, or copy a simpler mesh (its cost follows copies times faces)."
    elif many:
        hint = "Every render evaluates the copies again and drafts do not cap them: lower scatter's count or copy a simpler mesh; for subdivision, lower render levels or apply the modifiers."
    elif preset == "final":
        hint = "Lower render levels, apply modifiers, or use fewer subdivided objects; drafts cap subdivision for you."
    else:
        hint = "This draft already capped subdivision as far as it does (preset.changed lists it); apply modifiers or use fewer subdivided objects."
    return {"level": "look", "code": "blender_slow_evaluation", "message": "Evaluating the scene took %.1f s before the %s render; %s." % (evaluate, preset, what), "hint": hint, "frame": frame}


def _fcurves(action):
    """An action's F-curves, for layered (slotted) actions as well as the older flat ones."""
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def _mute_animation(ob, path, saver):
    """Mute every F-curve and driver on `ob` that writes `path`, so neither a frame change nor the
    render's own evaluation puts back a value a draft lowered. Returns how many were muted."""
    ad = ob.animation_data
    if ad is None:
        return 0
    curves = list(ad.drivers)
    actions = [ad.action] if ad.action else []
    actions += [s.action for t in ad.nla_tracks for s in t.strips if s.action]
    for a in actions:
        curves += _fcurves(a)
    n = 0
    for fc in curves:
        if fc.data_path == path and saver.set(fc, "mute", True):
            n += 1
    return n


def _cap(c, level, saver):
    m = c["modifier"]
    saver.set(m, "render_levels", level)
    return _mute_animation(c["object"], m.path_from_id("render_levels"), saver)

def _cap_modifiers(scene, saver, report):
    costs = subdivision_costs(scene)
    for c in costs:
        if c["viewport"] < c["level"]:
            muted = _cap(c, c["viewport"], saver)
            report["changed"].append({"object": c["object"].name, "modifier": c["modifier"].name, "type": c["modifier"].type, "renderLevels": [c["level"], c["viewport"]], "why": "viewport level", **({"animationMuted": muted} if muted else {})})
            c["seconds"] = c["seconds"] * c["viewport"] / max(1, c["level"])
            c["to"] = c["viewport"]
    total = sum(c["seconds"] for c in costs)
    for c in sorted(costs, key=lambda c: -c["seconds"]):
        if total <= DRAFT_BUDGET_S:
            break
        frm = c.get("to", c["level"])
        if frm == 0:
            continue
        muted = _cap(c, 0, saver)
        total -= c["seconds"]
        report["changed"].append({"object": c["object"].name, "modifier": c["modifier"].name, "type": c["modifier"].type, "renderLevels": [c["level"], 0], "why": "over the draft's evaluation budget (%.1f s estimated)" % (sum(x["seconds"] for x in costs)), **({"animationMuted": muted} if muted else {})})
    report["estimatedEvaluationSeconds"] = round(max(0.0, total), 3)


class DeviceUnavailable(Exception):
    """The render device a cloud worker requires is not there: the render is refused, never run on another."""

    def __init__(self, message, hint):
        super().__init__(message)
        self.hint = hint


# Software renderers (OpenGL, or Vulkan's lavapipe, which reports llvmpipe): EEVEE on one of
# these is a CPU render in disguise.
SOFTWARE_GL = ("llvmpipe", "softpipe", "swiftshader", "software rasterizer", "apple software renderer")


def required_device():
    """MONTAGE_BLENDER_DEVICE (OPTIX on a cloud GPU worker, METAL on a Mac, CPU to say so): when set,
    every render runs on that device or is refused, with no silent fallback."""
    v = os.environ.get("MONTAGE_BLENDER_DEVICE", "").strip().upper()
    return v or None


def _renderer(init=False):
    """The GPU renderer EEVEE and Workbench draw with ("vendor renderer"), or None.
    Background Blender sets up its GPU module only when something first draws, so asking before
    that raises. With init (a GPU is required), gpu.init() sets it up and the question is asked
    again: on a cloud GPU worker that is the NVIDIA driver through Vulkan, measured on an L40S
    inside the render sandbox (2026-11-21). A build with no GPU module, or a machine where init
    fails, reads as no renderer, and a required GPU refuses the render."""
    try:
        import gpu
    except ImportError:
        return None
    for first in (True, False):
        try:
            return "%s %s" % (gpu.platform.vendor_get(), gpu.platform.renderer_get())
        except Exception:  # noqa: BLE001 - not set up yet, or no renderer at all
            if not (first and init and hasattr(gpu, "init")):
                return None
            try:
                gpu.init()
            except Exception:  # noqa: BLE001 - no GPU context on this machine
                return None
    return None


GPU_KINDS = ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")
# What _gpu_devices found, by the kind asked for ("" for any), once per runner process: GPUs do not come and go while a
# runner lives. A load's factory reset puts Cycles' preferences back, so a found kind is selected again on every call.
_FOUND = {}


def _gpu_devices(only=None):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    key = only or ""
    if key not in _FOUND:
        kind, names = _probe_devices(prefs, only)
        _FOUND[key] = (kind, tuple(names))
        return kind, names
    kind, names = _FOUND[key]
    if kind is not None:
        _select_devices(prefs, kind)
    return kind, list(names)


def _select_devices(prefs, kind):
    """Use the devices of `kind` and no other, listing them again only when a factory reset emptied the list."""
    prefs.compute_device_type = kind
    if not any(d.type == kind for d in prefs.devices):
        prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == kind


def _probe_devices(prefs, only):
    for kind in (only,) if only else GPU_KINDS:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            return kind, [d.name for d in devs]
    return None, []


def needs_osl(scene):
    """Whether the scene uses OSL (a Script node in a material or the world, an OSL camera, or OSL
    switched on): the draft enables it and defaults to the CPU unless OptiX is required."""
    if scene.render.engine == "CYCLES" and scene.cycles.shading_system:
        return True
    cam = scene.camera
    if cam is not None and cam.type == "CAMERA" and cam.data.type == "CUSTOM":
        return True
    trees = [m.node_tree for m in bpy.data.materials if m.node_tree and m.users]
    if scene.world and scene.world.node_tree:
        trees.append(scene.world.node_tree)
    return any(n.type == "SCRIPT" for t in trees for n in t.nodes)


def _keep_persistent(r, on):
    """Turn persistent data on and remember the script's value (on), or put the script's value back."""
    if on:
        if KEPT["persistent"] is None:
            KEPT["persistent"] = r.use_persistent_data
        r.use_persistent_data = True
    elif KEPT["persistent"] is not None:
        r.use_persistent_data = KEPT["persistent"]
        KEPT["persistent"] = None


def _cycles(scene, saver, report, pct):
    """The cycles tier: the settings it caps, and the device it renders on."""
    r = scene.render
    c = scene.cycles
    own = r.engine == "CYCLES"
    saver.set(r, "engine", "CYCLES")
    saver.set(r, "resolution_percentage", pct)
    osl = needs_osl(scene)
    want = required_device()
    if osl:
        saver.set(c, "shading_system", True)
    if osl and want != "OPTIX":
        saver.set(c, "device", "CPU")
        where = "the CPU (the scene uses OSL)"
        gpu = False
    elif want == "CPU":
        saver.set(c, "device", "CPU")
        where = "the CPU (required by this worker)"
        gpu = False
    else:
        kind, _names = _gpu_devices(only=want)
        gpu = kind is not None
        saver.set(c, "device", "GPU" if gpu else "CPU")
        where = ("%s%s" % (kind.title() if kind != "OPTIX" else "OptiX", " (MetalRT %s)" % bpy.context.preferences.addons["cycles"].preferences.metalrt.lower() if kind == "METAL" else "")) if gpu else "the CPU (no GPU found)"
    report["settings"].append("Cycles on %s at %d%% (%dx%d)" % (where, pct, r.resolution_x * pct // 100, r.resolution_y * pct // 100))
    lowered = []
    for k, cap in CYCLES_DRAFT.items():
        v = min(cap, getattr(c, k)) if own else cap
        if saver.set(c, k, v) and own:
            lowered.append(k)
    saver.set(c, "use_adaptive_sampling", True)
    saver.set(c, "adaptive_threshold", max(CYCLES_THRESHOLD, c.adaptive_threshold if own else 0.0))
    saver.set(c, "adaptive_min_samples", 0)
    saver.set(c, "use_denoising", True)
    saver.set(c, "denoiser", "OPENIMAGEDENOISE")
    saver.set(c, "denoising_use_gpu", gpu)
    saver.set(c, "denoising_quality", "FAST")
    saver.set(c, "denoising_prefilter", "FAST")
    saver.set(c, "caustics_reflective", False)
    saver.set(c, "caustics_refractive", False)
    if not c.sample_clamp_indirect or c.sample_clamp_indirect > 10:
        saver.set(c, "sample_clamp_indirect", 10.0)
    report["settings"].append("%d samples, adaptive (threshold %g), OpenImageDenoise on the %s" % (c.samples, c.adaptive_threshold, "GPU" if gpu else "CPU"))
    report["settings"].append("light paths: max %d bounces (diffuse %d, glossy %d, transmission %d, transparent %d, volume %d), no caustics" % (c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces, c.volume_bounces))
    if lowered:
        report["settings"].append("lowered from the script's own: %s" % ", ".join(lowered))
    _keep_persistent(r, True)
    report["settings"].append("persistent data on, kept between Cycles stills")

def ensure_device(scene, saver, report):
    """Put the render on the required device, or refuse it; record which device made the frames."""
    want = required_device()
    r = scene.render
    if r.engine == "CYCLES":
        c = scene.cycles
        if want is None:
            if c.device == "GPU":
                kind, names = _gpu_devices()
                report["settings"].append("Cycles on %s" % kind if kind else "Cycles asked for the GPU but none was found: CPU")
                report["device"] = "Cycles %s" % (kind or "CPU")
            else:
                report["device"] = "Cycles CPU"
        elif want == "CPU":
            saver.set(c, "device", "CPU")
            saver.set(c, "denoising_use_gpu", False)
            report["device"] = "Cycles CPU"
        else:
            if want != "OPTIX" and c.shading_system:
                raise DeviceUnavailable(
                    "This worker must render Cycles on %s, which cannot run this scene's OSL; the render was refused rather than run on the CPU." % want,
                    "Restart the Montage daemon with MONTAGE_BLENDER_DEVICE=CPU, or remove the scene's OSL shaders and camera.",
                )
            kind, names = _gpu_devices(only=want)
            if kind is None:
                raise DeviceUnavailable(
                    "This worker must render Cycles on %s and Blender found no %s device; the render was refused rather than run on the CPU." % (want, want),
                    "The GPU worker's driver or Blender cannot see the GPU: check nvidia-smi on the image and that bwrap binds /dev/nvidia* (docs/CLOUD.md).",
                )
            saver.set(c, "device", "GPU")
            if report.get("name") == "final" and c.use_denoising and c.denoiser == "OPENIMAGEDENOISE" and not _property_is_set(c, "denoising_use_gpu"):
                saver.set(c, "denoising_use_gpu", True)
            report["settings"].append("Cycles on %s" % kind)
            report["device"] = "Cycles %s (%s)" % (kind, ", ".join(names))
        if report.get("name") == "final" and c.use_denoising and c.denoiser == "OPENIMAGEDENOISE":
            report["settings"].append("OpenImageDenoise requested on the %s" % ("GPU" if c.denoising_use_gpu else "CPU"))
        return
    ren = _renderer(init=want is not None and want != "CPU")
    label = "EEVEE" if r.engine.startswith("BLENDER_EEVEE") else "Workbench" if r.engine == "BLENDER_WORKBENCH" else r.engine
    if want is not None and want != "CPU" and (ren is None or any(s in ren.lower() for s in SOFTWARE_GL)):
        raise DeviceUnavailable(
            "This worker must render %s on the GPU (%s), and Blender's GPU renderer is %s; the render was refused rather than run in software." % (label, want, ren or "unavailable"),
            "Run the GPU worker with the NVIDIA driver's EGL and Vulkan libraries and /dev/nvidia* bound into the sandbox (docs/CLOUD.md); Blender 5.3 uses Vulkan on Linux and falls back to OpenGL.",
        )
    report["device"] = "%s on %s" % (label, ren or "an unknown renderer")

def apply(scene, name, saver, still=True, full_size=False):
    """Apply preset `name`. Returns the report listed in the result. With full_size a draft keeps
    the scene's own size (an element: the timeline places it pixel for pixel)."""
    if name not in PRESETS:
        raise ValueError("unknown preset %r; presets: %s" % (name, ", ".join(PRESETS)))
    r = scene.render
    im = r.image_settings
    report = {"name": name, "settings": [], "changed": []}
    if name != "cycles":
        _keep_persistent(r, False)
    if name == "final":
        saver.set(im, "file_format", "PNG")
        saver.set(im, "color_mode", "RGBA" if r.film_transparent else "RGB")
        saver.set(im, "color_depth", "8")
        report["settings"].append("the script's own engine (%s), samples and size (%d%%)" % (r.engine, r.resolution_percentage))
        if r.engine == "CYCLES" and not still and not _property_is_set(r, "use_persistent_data"):
            saver.set(r, "use_persistent_data", True)
            report["settings"].append("persistent scene data across animation frames")
        ensure_device(scene, saver, report)
        return report
    if name == "fast":
        engine, pct, samples = "BLENDER_EEVEE", max(1, round(48000 / max(1, r.resolution_x))), 4
    elif name == "draft":
        engine, pct, samples = "BLENDER_EEVEE", 50, 16
    elif name == "cycles":
        engine, pct, samples = "CYCLES", 50, None
    else:
        engine, pct, samples = "BLENDER_WORKBENCH", 50, None
    if full_size:
        pct = r.resolution_percentage
    if engine == "CYCLES":
        _cycles(scene, saver, report, pct)
    else:
        # A draft never takes more EEVEE samples than the script's own render would.
        if samples and r.engine == "BLENDER_EEVEE":
            samples = min(samples, scene.eevee.taa_render_samples)
        saver.set(r, "engine", engine)
        saver.set(r, "resolution_percentage", pct)
        report["settings"].append("%s at %d%% (%dx%d)" % ("EEVEE" if engine == "BLENDER_EEVEE" else "Workbench", pct, r.resolution_x * pct // 100, r.resolution_y * pct // 100))
        if samples:
            saver.set(scene.eevee, "taa_render_samples", samples)
            report["settings"].append("%d samples" % samples)
        else:
            sh = scene.display.shading
            saver.set(sh, "light", "STUDIO")
            saver.set(sh, "color_type", "MATERIAL")
            report["settings"].append("studio light, material viewport colours: for framing and blocking, unsuitable for judging materials or lighting")
    if r.use_motion_blur and saver.set(r, "use_motion_blur", False):
        report["settings"].append("motion blur off")
    if still:
        saver.set(im, "file_format", "JPEG")
        saver.set(im, "color_mode", "RGB")
        saver.set(im, "quality", 80)
        report["settings"].append("JPEG quality 80")
    else:
        saver.set(im, "file_format", "PNG")
        saver.set(im, "color_mode", "RGBA" if r.film_transparent else "RGB")
    _cap_modifiers(scene, saver, report)
    ensure_device(scene, saver, report)
    return report


class Timer:
    """Splits a render into evaluation (render_pre to the first stats) and the render proper."""

    def __init__(self):
        self.pre = None
        self.stats = None

    def on_pre(self, *_a):
        if self.pre is None:
            self.pre = time.perf_counter()

    def on_stats(self, *_a):
        if self.stats is None:
            self.stats = time.perf_counter()


TIMER = Timer()


@bpy.app.handlers.persistent
def _pre(*a):
    TIMER.on_pre(*a)


@bpy.app.handlers.persistent
def _stats(*a):
    TIMER.on_stats(*a)


OWN_HANDLERS = (_pre, _stats)


def install_handlers():
    if _pre not in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.append(_pre)
    if _stats not in bpy.app.handlers.render_stats:
        bpy.app.handlers.render_stats.append(_stats)


def seek(scene, frame):
    """Evaluate scene frame `frame` (animation included). Returns the seconds it took."""
    t0 = time.perf_counter()
    scene.frame_set(frame)
    return time.perf_counter() - t0


def gpu_ready():
    """Whether Blender's GPU module is set up in this process. Until it is, Blender evaluates
    subdivision on the CPU, and from then on on the GPU (Preferences, GPU subdivision), which draws
    the same meshes a few levels apart (up to 17 on 30 subdivided spheres, Blender 5.3 on llvmpipe).
    The loop's first render in a fresh process sets it up, so its later frames go through the GPU;
    one call evaluates an unchanging mesh once, so a range that started in one call before the GPU
    was set up drew every frame as the loop drew its first."""
    return _renderer() is not None


def set_up_gpu():
    """Set Blender's GPU module up before any frame renders (gpu.init()), as a range's first render
    sets it up for the frames after it: a range that continues a shot whose earlier frames rendered
    in another process then draws its first frame as that shot's later frames were drawn, not as a
    first frame (gpu_ready). Nothing happens where it is set up already or Blender has none."""
    if not gpu_ready():
        _renderer(init=True)


def hand_over(out_dir, film_frame, src, seconds, device):
    """Give a finished frame its film name, f<film_frame, 6 digits>.png in out_dir, only once its
    file is whole: Blender wrote it under another name (src), its seconds go beside it first as
    f<frame>.json (seek, evaluate and capture together, and the device), and then the frame is
    renamed into place. The daemon takes a frame by its name alone, as soon as it appears, so a
    name always means a whole file with its seconds already there; its length goes beside it too, so
    the daemon can tell a whole file from a cut one. Returns the frame's path."""
    side = os.path.join(out_dir, "f%06d.json" % film_frame)
    with open(side + ".tmp", "w") as fh:
        json.dump({"seconds": round(max(0.0, seconds), 4), "device": device, "bytes": os.path.getsize(src)}, fh)
    os.replace(side + ".tmp", side)
    dst = os.path.join(out_dir, "f%06d.png" % film_frame)
    os.replace(src, dst)
    return dst


class FramesMissing(Exception):
    """One render call ended without an image for every frame of its range."""

    def __init__(self, missing, result):
        super().__init__("frames with no image: %s" % missing[:10])
        self.missing = missing
        self.result = result


class RenderCancelled(Exception):
    """One render call did not finish (for example Blender returned CANCELLED) although every
    expected frame file was written and renamed."""

    def __init__(self, result):
        super().__init__("render call did not finish: %s" % (", ".join(result) or "nothing"))
        self.result = result


class NamingFailed(Exception):
    """A frame of one call was written but could not be given its film name."""

    def __init__(self, frame, error, delivered=()):
        super().__init__("frame %d: %s: %s" % (frame, type(error).__name__, error))
        self.frame = frame
        self.error = error
        self.delivered = list(delivered)


def render_range(scene, first, n, out_dir, film_first, saver, device=None):
    """Render scene frames first .. first + n - 1 in one render(animation=True), as
    f<film_first + k, 6 digits>.png in out_dir, each handed over as soon as Blender has written it
    (hand_over: its seconds beside it, then its name; the daemon keeps each f*.png as it appears, and
    Blender's "Fra:" lines extend the deadline as they do in the loop). Only for a film that asked
    (loop.py). The scene's own frame range is never changed; afterwards on success the scene is at the range's last frame, where the loop leaves it,
    and on error the scene stays where Blender left it. Returns (paths, stages) with stages summed
    over the frames as the loop sums them: seek (the previous frame's write to render_pre), evaluate
    (render_pre to the first render status) and capture (to the frame's write). Raises NamingFailed
    when a frame could not be renamed (carrying the first error and the film frames delivered),
    FramesMissing when a frame has no image after the call, and RenderCancelled when every expected
    frame file exists but Blender did not return FINISHED."""
    if n < 2:
        raise ValueError("one call is for two frames or more; a single frame renders with render_frame")
    install_handlers()
    r = scene.render
    clock = time.perf_counter
    st = {"seek": 0.0, "evaluate": 0.0, "capture": 0.0}
    cur = {}
    last = [clock()]
    failed = []
    delivered = []
    placeholders = []
    end = first + n - 1

    def target(f):
        return os.path.join(out_dir, "f%06d.png" % (film_first + f - first))

    def on_pre(*_a):
        cur.clear()
        cur["pre"] = clock()

    def on_stats(*_a):
        if "pre" in cur and "stats" not in cur:
            cur["stats"] = clock()

    def on_write(sc, *_a):
        f = sc.frame_current
        if failed:
            return
        t = clock()
        try:
            hand_over(out_dir, film_first + f - first, r.frame_path(frame=f), t - last[0], device)
        except Exception as e:  # noqa: BLE001 - Blender prints and drops what a handler raises
            failed.append((film_first + f - first, e))
            # The call cannot be stopped from a handler; with use_overwrite off it skips every frame
            # whose file already exists, so best-effort empty files ask Blender to skip the rest.
            for g in range(f + 1, end + 1):
                try:
                    p = r.frame_path(frame=g)
                    open(p, "wb").close()
                    placeholders.append(p)
                except Exception:  # noqa: BLE001 - keep the first error even if placeholders fail
                    break
            return
        delivered.append(film_first + f - first)
        pre = cur.get("pre", last[0])
        stats = cur.get("stats", pre)
        st["seek"] += pre - last[0]
        st["evaluate"] += stats - pre
        st["capture"] += t - stats
        last[0] = t
        cur.clear()

    hooks = ((bpy.app.handlers.render_pre, on_pre), (bpy.app.handlers.render_stats, on_stats), (bpy.app.handlers.render_write, on_write))
    for lst, fn in hooks:
        lst.append(fn)
    try:
        # Blender's own names first (r<scene frame>), renamed to the film's by on_write: the daemon reads only f*.png.
        saver.set(r, "filepath", os.path.join(out_dir, "r######"))
        saver.set(r, "use_file_extension", True)
        # Off, so a frame whose file exists is skipped (on_write's stop); out_dir starts empty.
        saver.set(r, "use_overwrite", False)
        saver.set(r, "use_placeholder", False)
        # An animation call writes nothing with save_output off, where a still with write_still did.
        if hasattr(r, "save_output"):
            saver.set(r, "save_output", True)
        try:
            result = bpy.ops.render.render(animation=True, frame_start=first, frame_end=end)
        except RuntimeError:
            # A write Blender itself fails after a rename already failed: the rename came first and is the error to report.
            if not failed:
                raise
            result = set()
    finally:
        for lst, fn in hooks:
            while fn in lst:
                lst.remove(fn)
        for p in placeholders:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
    if failed:
        raise NamingFailed(failed[0][0], failed[0][1], delivered)
    frames = [target(first + k) for k in range(n)]
    missing = [film_first + k for k, p in enumerate(frames) if not os.path.exists(p)]
    if missing:
        raise FramesMissing(missing, sorted(result))
    if "FINISHED" not in result:
        raise RenderCancelled(sorted(result))
    if scene.frame_current != end:
        scene.frame_set(end)
    return frames, st


def render_frame(scene, frame, out, saver):
    """Render scene frame `frame` to `out`. Returns (seek, evaluate, capture) seconds. Presets
    are applied after the frame is evaluated, and their caps mute the animation that would undo them."""
    install_handlers()
    t0 = time.perf_counter()
    if scene.frame_current != frame:
        scene.frame_set(frame)
    t1 = time.perf_counter()
    saver.set(scene.render, "filepath", out)
    TIMER.pre = TIMER.stats = None
    bpy.ops.render.render(write_still=True)
    t2 = time.perf_counter()
    pre = TIMER.pre or t1
    stats = TIMER.stats or pre
    return t1 - t0, (pre - t1) + (stats - pre), t2 - stats


def written(out):
    if os.path.exists(out):
        return out
    for ext in (".jpg", ".png"):
        if os.path.exists(out + ext):
            return out + ext
    return None
