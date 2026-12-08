# SPDX-License-Identifier: GPL-3.0-or-later
"""Request handlers. Every bpy call runs here, on Blender's main thread."""
import __future__
import ast
import builtins
import importlib
import os
import random
import shutil
import sys
import time

import bpy
import mathutils

from . import describe as D
from . import errors
from . import hold as HOLD
from . import loop as L
from . import render as R
from . import split as S
from . import validate as V

HELPERS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


class RunnerError(Exception):
    def __init__(self, info):
        super().__init__(info.get("message", ""))
        self.info = info


def fail(code, message, hint, **extra):
    info = {"code": code, "type": "MontageError", "message": message, "hint": hint}
    info.update(extra)
    return RunnerError(info)


class State:
    def __init__(self, token, protocol):
        self.token = token
        self.protocol = protocol
        self.root = None
        self.entry = None
        self.loaded = False
        self.modified = False
        self.roots = set()
        self.path_dirs = []
        self.reads = []
        # Object name -> (file, line) of the script line that made it, for findings.
        self.lines = {}
        self.pending_still = None
        self.checked_still = None

    def roots_for_errors(self):
        return [self.root] if self.root else []


def _ms(t):
    return round(t * 1000, 2)


def hello(state, _req):
    return {"token": state.token, "protocol": state.protocol, "blender": bpy.app.version_string, "python": sys.version.split()[0], "pid": os.getpid()}


def _code_file(fn):
    """The file a callable's code lives in, through partials, bound methods and callable objects."""
    seen = 0
    while seen < 8:
        seen += 1
        if hasattr(fn, "func") and callable(getattr(fn, "func")):
            fn = fn.func
        elif hasattr(fn, "__func__"):
            fn = fn.__func__
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__
        else:
            break
    code = getattr(fn, "__code__", None)
    if code is None and not hasattr(fn, "__code__"):
        call = getattr(type(fn), "__call__", None)
        code = getattr(call, "__code__", None)
    return os.path.realpath(code.co_filename) if code is not None else None


def _blender_dirs():
    dirs = set()
    for kind in ("LOCAL", "SYSTEM"):
        try:
            p = bpy.utils.resource_path(kind)
            if p:
                dirs.add(os.path.realpath(p))
        except Exception:  # noqa: BLE001
            pass
    for p in bpy.utils.script_paths():
        dirs.add(os.path.realpath(p))
    return tuple(d for d in dirs if d)


BLENDER_DIRS = _blender_dirs()
RUNNER_DIR = os.path.dirname(os.path.realpath(__file__))
# What Blender itself registered at startup (add-ons enabled by --factory-startup).
BASELINE_HANDLERS = {id(fn) for name in dir(bpy.app.handlers) if isinstance(getattr(bpy.app.handlers, name), list) for fn in getattr(bpy.app.handlers, name)}
BASELINE_NAMESPACE = set(bpy.app.driver_namespace.keys())
# The same, as the objects themselves, for a film that asks for one render call (loop.refusals):
# Blender 5.3 registers no new handler object on a factory reset (probed), so any other object on a
# list a render runs is the film's, whatever its code or module say.
BASELINE_OBJECTS = {name: list(getattr(bpy.app.handlers, name)) for name in dir(bpy.app.handlers) if isinstance(getattr(bpy.app.handlers, name), list)}
FILM_TIMERS = []
_register_timer = bpy.app.timers.register


def _record_timer(function, *args, **kwargs):
    FILM_TIMERS.append(function)
    return _register_timer(function, *args, **kwargs)


# Every timer is registered through this from now on: scripts run only after the runner starts.
bpy.app.timers.register = _record_timer


def _blenders(fn):
    if fn in R.OWN_HANDLERS or id(fn) in BASELINE_HANDLERS:
        return True
    f = _code_file(fn)
    return f is not None and (f.startswith(RUNNER_DIR + os.sep) or any(f.startswith(d + os.sep) for d in BLENDER_DIRS))


def clear_film_state():
    """Remove everything a film registered that outlives its scene: app handlers (a persistent
    load_post runs during the factory reset itself), timers, and driver-namespace entries.
    Blender's own handlers and the runner's stay. Returns what was removed, by kind."""
    removed = {"handlers": 0, "timers": 0, "driverNamespace": 0, "duplicates": 0}
    for name in dir(bpy.app.handlers):
        lst = getattr(bpy.app.handlers, name)
        if not isinstance(lst, list):
            continue
        seen = set()
        # Newest first: Blender 5.2 registers pose_library's load_post handler again on every
        # factory reset, so its own handlers pile up in a kept process; keep the newest of each.
        for fn in reversed(list(lst)):
            if not _blenders(fn):
                lst.remove(fn)
                removed["handlers"] += 1
                continue
            key = (_code_file(fn), getattr(fn, "__qualname__", None) or repr(fn))
            if key in seen and fn not in R.OWN_HANDLERS:
                lst.remove(fn)
                removed["duplicates"] += 1
            seen.add(key)
    while FILM_TIMERS:
        fn = FILM_TIMERS.pop()
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
            removed["timers"] += 1
    ns = bpy.app.driver_namespace
    for k in [k for k in ns.keys() if k not in BASELINE_NAMESPACE]:
        del ns[k]
        removed["driverNamespace"] += 1
    return removed


def seed_everything():
    """The same random state before every load, in a fresh runner or a reused one."""
    random.seed(0)
    try:
        import numpy

        numpy.random.seed(0)
    except ImportError:
        pass
    # Not 0: Blender reads seed 0 as "seed from the time of day".
    mathutils.noise.seed_set(1)

def _purge(roots):
    """Forget every module loaded from a project folder, so an edited helper is imported fresh."""
    dropped = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        real = os.path.realpath(f)
        if any(real.startswith(r + os.sep) for r in roots):
            del sys.modules[name]
            dropped.append(name)
    importlib.invalidate_caches()
    return dropped


class _OpProxy:
    __slots__ = ("_op", "_stats")

    def __init__(self, op, stats):
        self._op = op
        self._stats = stats

    def __call__(self, *a, **k):
        t = time.perf_counter()
        try:
            return self._op(*a, **k)
        finally:
            self._stats[0] += 1
            self._stats[1] += time.perf_counter() - t

    def __getattr__(self, n):
        return getattr(self._op, n)

    def __repr__(self):
        return repr(self._op)


class _SubProxy:
    __slots__ = ("_sub", "_stats")

    def __init__(self, sub, stats):
        self._sub = sub
        self._stats = stats

    def __getattr__(self, n):
        return _OpProxy(getattr(self._sub, n), self._stats)

    def __dir__(self):
        return dir(self._sub)


class _OpsProxy:
    """Counts and times bpy.ops calls while a script runs, for the slow-build hint."""

    def __init__(self, real, stats):
        self._real = real
        self._stats = stats

    def __getattr__(self, n):
        return _SubProxy(getattr(self._real, n), self._stats)

    def __dir__(self):
        return dir(self._real)


def _rel(path, root):
    real = os.path.realpath(path)
    return real[len(root) + 1 :].replace(os.sep, "/") if real.startswith(root + os.sep) else None


def run_tracked(src, path, g, rel):
    """Run a script one top-level statement at a time, in one namespace, and note which statement
    made each new object, so a finding about an object can name its line. Returns {name: (rel, line)}."""
    tree = ast.parse(src, path)
    flags = 0
    made = {}
    names = set(bpy.data.objects.keys())
    count = len(bpy.data.objects)
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            for a in stmt.names:
                feature = getattr(__future__, a.name, None)
                if feature is not None:
                    flags |= feature.compiler_flag
        exec(compile(ast.Module(body=[stmt], type_ignores=[]), path, "exec", flags=flags, dont_inherit=True), g)
        n = len(bpy.data.objects)
        if n != count:
            now = set(bpy.data.objects.keys())
            for name in now - names:
                made[name] = (rel, stmt.lineno)
            names, count = now, n
    return made


def load(state, req):
    root = os.path.realpath(req["root"])
    entry = os.path.join(root, req["entry"])
    t0 = time.perf_counter()
    state.loaded = False
    state.pending_still = None
    state.checked_still = None
    # Before the reset: a film's persistent load_post handler would otherwise run inside it.
    cleared = clear_film_state()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Drivers with Python expressions stay off under --factory-startup; the script is already
    # arbitrary Python, so allowing its drivers adds nothing it could not do itself.
    bpy.context.preferences.filepaths.use_scripts_auto_execute = True
    clear_film_state()
    R.KEPT["persistent"] = None
    R.install_handlers()
    dropped = _purge(state.roots | {root})
    for d in state.path_dirs:
        while d in sys.path:
            sys.path.remove(d)
    entry_dir = os.path.dirname(entry)
    state.path_dirs = [entry_dir] + ([root] if root != entry_dir else [])
    for d in reversed(state.path_dirs):
        sys.path.insert(0, d)
    if HELPERS_DIR not in sys.path:
        sys.path.append(HELPERS_DIR)
    state.roots.add(root)
    state.root = root
    state.entry = entry
    state.lines = {}
    library = sys.modules.get("montage.scene")
    if library is not None:
        library._reset()
    seed_everything()
    t1 = time.perf_counter()
    stats = [0, 0.0]
    real_ops = bpy.ops
    real_mod = sys.modules.get("bpy.ops")
    proxy = _OpsProxy(real_ops, stats)
    try:
        with open(entry, encoding="utf-8") as f:
            src = f.read()
        g = {"__name__": "__main__", "__file__": entry, "__builtins__": builtins, "PARAMS": req.get("params") or {}}
        bpy.ops = proxy
        sys.modules["bpy.ops"] = proxy
        state.lines = run_tracked(src, entry, g, req["entry"])
    except FileNotFoundError as e:
        if getattr(e, "filename", None) == entry:
            raise fail("blender_entry_missing", "The entry script %s does not exist." % req["entry"], "Create film/%s, or open the project with template 'blender-shot'." % req["entry"], file=req["entry"], stage="load") from None
        raise RunnerError(errors.describe(e, [root], "load")) from None
    except BaseException as e:  # noqa: BLE001 - SystemExit from a script is a failure too
        if isinstance(e, KeyboardInterrupt):
            raise
        raise RunnerError(errors.describe(e, [root], "load")) from None
    finally:
        bpy.ops = real_ops
        if real_mod is not None:
            sys.modules["bpy.ops"] = real_mod
    t2 = time.perf_counter()
    state.loaded = True
    state.modified = False
    reads = set([req["entry"]])
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        rel = _rel(f, root) if f else None
        if rel:
            reads.add(rel)
    for img in bpy.data.images:
        if img.source in ("FILE", "SEQUENCE") and img.filepath:
            rel = _rel(bpy.path.abspath(img.filepath), root)
            if rel:
                reads.add(rel)
    state.reads = sorted(reads)
    library = sys.modules.get("montage.scene")
    for name, (path, line) in (getattr(library, "CREATED", None) or {}).items():
        rel = _rel(path, root)
        if rel:
            state.lines[name] = (rel, line)
    scene = bpy.context.scene
    t3 = time.perf_counter()
    found = D.findings(scene, [root]) + V.scene_checks(scene, state.lines)
    t_check = time.perf_counter() - t3
    build = t2 - t1
    if build > 1.0 and stats[1] > 0.5 * build:
        found.append(
            {
                "level": "look",
                "code": "blender_slow_ops_build",
                "message": "The script took %.1f s, %.1f s of it in %d bpy.ops calls." % (build, stats[1], stats[0]),
                "hint": "Build with the data API instead of operators (bpy.data.meshes.new with bmesh, ob.modifiers.new, or montage's primitive helper): each operator call updates the whole scene.",
                "file": req["entry"],
            }
        )
    return {"stages": {"reset": _ms(t1 - t0), "script": _ms(build), "check": _ms(t_check)}, "ops": {"count": stats[0], "ms": _ms(stats[1])}, "dropped": dropped, "cleared": cleared, "reads": state.reads, "structure": D.structure(scene), "findings": found}


def _need_loaded(state):
    if not state.loaded:
        raise fail("blender_not_loaded", "No script is loaded.", "Fix the script error the last still or describe reported, then call again.")


def _scene_frame(scene, f):
    n = scene.frame_end - scene.frame_start + 1
    if f < 0 or f >= max(1, n):
        raise fail("frame_out_of_range", "Frame %d is outside the film (frames 0 to %d)." % (f, max(1, n) - 1), "Frame 0 is the scene's frame_start (%d); describe gives the length." % scene.frame_start, frame=f)
    return scene.frame_start + f


def describe(state, req):
    _need_loaded(state)
    scene = bpy.context.scene
    t0 = time.perf_counter()
    if req.get("splitOnly"):
        # Whether its frames render the same apart, and nothing else: no frame is set and nothing is evaluated (a frame change
        # runs the film's handlers), so asking changes nothing the render after it draws.
        return {"split": _checked_split(scene), "stages": {"describe": _ms(time.perf_counter() - t0)}}
    if req.get("frame") is not None:
        scene.frame_set(_scene_frame(scene, int(req["frame"])))
    film_frame = scene.frame_current - scene.frame_start
    out = {"structure": D.structure(scene), "findings": D.findings(scene, [state.root]) + _checked(lambda: V.frame_checks(scene, state.lines, film_frame))}
    if state.checked_still and state.checked_still["frame"] == film_frame:
        out["findings"] += state.checked_still["findings"]
    if req.get("scene"):
        out["scene"] = D.describe(scene, [state.root], limit=int(req.get("limit") or 60))
        # Whether its frames can render apart (in chunks, on other machines): a scene question, read at load's state.
        out["scene"]["split"] = _checked_split(scene)
        if req.get("visibility"):
            t1 = time.perf_counter()
            vis, sky = D.shares(D.ray_grid(scene, 96, 54))
            out["scene"]["visibility"] = {"grid": [96, 54], "objects": vis, "sky": sky, "ms": _ms(time.perf_counter() - t1)}
    out["stages"] = {"describe": _ms(time.perf_counter() - t0)}
    return out


def _checked_split(scene):
    """A guard that breaks says the scene is not safe to split, never costs the describe."""
    try:
        namespace = {k: v for k, v in bpy.app.driver_namespace.items() if k not in BASELINE_NAMESPACE}
        return S.split_safety(scene, bpy.app.handlers, _blenders, quiet=L.QUIET_LISTS, namespace=namespace)
    except Exception as e:  # noqa: BLE001
        return {"safe": False, "reasons": [{"code": "blender_split_check_failed", "message": "Montage could not check whether the scene renders the same in chunks: %s: %s" % (type(e).__name__, e), "hint": "The element renders in one piece; report this to Montage."}]}


def inspect(state, req):
    _need_loaded(state)
    scene = bpy.context.scene
    if scene.camera is None:
        raise fail("blender_no_camera", "The scene has no camera, so no region of the frame exists.", "Add a camera: from montage import camera.")
    t0 = time.perf_counter()
    scene.frame_set(_scene_frame(scene, int(req.get("frame") or 0)))
    W, H = D.size_of(scene, 100)
    reg = req.get("region") or {"x": 0, "y": 0, "width": W, "height": H}
    x0, y0 = max(0, int(reg["x"])), max(0, int(reg["y"]))
    x1, y1 = min(W, int(reg["x"] + reg["width"])), min(H, int(reg["y"] + reg["height"]))
    if x1 <= x0 or y1 <= y0:
        raise fail("region_empty", "The region %r is outside the %dx%d frame." % (reg, W, H), "Give x, y, width and height in pixels of the full-size frame.")
    region = {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
    nx = max(4, min(96, round(96 * region["width"] / W)))
    ny = max(4, min(54, round(54 * region["height"] / H)))
    objs, sky = D.shares(D.ray_grid(scene, nx, ny, region))
    return {"region": region, "frameSize": [W, H], "grid": [nx, ny], "objects": objs, "sky": sky, "stages": {"inspect": _ms(time.perf_counter() - t0)}}


def _apply(scene, preset, saver, stage, **kw):
    try:
        return R.apply(scene, preset, saver, **kw)
    except R.DeviceUnavailable as e:
        raise fail("gpu_unavailable", str(e), e.hint, stage=stage)


def still(state, req):
    _need_loaded(state)
    scene = bpy.context.scene
    if scene.camera is None:
        raise fail("blender_no_camera", "The scene has no camera, so nothing can render.", "Add one: from montage.scene import camera; camera(at=(0, -8, 2), aim=(0, 0, 1)).", stage="still")
    frame = _scene_frame(scene, int(req["frame"]))
    preset = req.get("preset") or "draft"
    saver = R.Saver()
    t0 = time.perf_counter()
    try:
        # Evaluate the frame first: a frame change re-applies animation, so caps go on after it.
        R.seek(scene, frame)
        report = _apply(scene, preset, saver, "still", still=True)
        ext = ".png" if preset == "final" else ".jpg"
        out = req["out"] + ext
        t_apply = time.perf_counter() - t0
        seek, evaluate, capture = R.render_frame(scene, frame, out, saver)
        w, h = D.size_of(scene)
        # What the render evaluated, read before the preset's caps are taken back (blender-5).
        heavy = R.heaviest(scene) if evaluate > 1.0 else []
        copies = R.instance_costs(scene) if evaluate > 1.0 else []
    finally:
        saver.restore()
    path = R.written(out)
    if path is None:
        raise fail("blender_render_failed", "Blender rendered but wrote no image.", "Check the log tail in this error; a compositor without a Composite output can cause this.", stage="still")
    # main.py sends the image reply before running any validation, still on Blender's main thread.
    # The daemon keeps this path until the following hello barrier has answered.
    state.pending_still = (scene, path, int(req["frame"]), preset)
    found = [{"level": "look", "code": "blender_checks_pending", "message": "Frame and image checks run after this image's reply.", "hint": "Call describe at this frame for the completed findings."}]
    if evaluate > 1.0:
        found.append(R.slow_evaluation(evaluate, preset, heavy, copies, int(req["frame"])))
    return {
        "path": path,
        "mime": "image/png" if path.endswith(".png") else "image/jpeg",
        "width": w,
        "height": h,
        "preset": report,
        "checksPending": True,
        "stages": {"seek": _ms(t_apply + seek), "evaluate": _ms(evaluate), "capture": _ms(capture)},
        "findings": found,
    }


def after_reply(state):
    """Finish validation before accepting another scene request. Never call bpy on a second thread."""
    pending = state.pending_still
    state.pending_still = None
    if pending is None:
        return
    scene, path, frame, preset = pending
    found = _checked(lambda: V.frame_checks(scene, state.lines, frame, preset))
    found += _checked(lambda: V.image_checks(path, frame))
    state.checked_still = {"frame": frame, "preset": preset, "findings": found}


def _checked(run):
    """A check that breaks must never cost the agent its still: it becomes a finding instead."""
    try:
        return run()
    except Exception as e:  # noqa: BLE001
        return [{"level": "look", "code": "blender_check_failed", "message": "A Montage check failed: %s: %s" % (type(e).__name__, e), "hint": "The image is still right; report this to Montage."}]


def _with_refusals(info, found):
    notes = " ".join(x["message"] for x in found)
    hints = " ".join(x["hint"] for x in found if x.get("hint"))
    info["message"] = "%s %s" % (info["message"], notes) if info.get("message") else notes
    if hints:
        info["hint"] = "%s %s" % (hints, info["hint"]) if info.get("hint") else hints
    return info


def _delivered_words(got):
    """What a failed one-call range had handed over before it failed."""
    if not got:
        return "no film frames had been written"
    if len(got) == 1:
        return "film frame %d was written before the failure" % got[0]
    if got == list(range(got[0], got[-1] + 1)):
        return "film frames %d to %d were written before the failure" % (got[0], got[-1])
    return "film frames %s were written before the failure" % ", ".join(str(x) for x in got)


def _frame(scene, frame, film_frame, out_dir, saver, st, device):
    """Render one frame under a name of Blender's own, then hand it over (render.hand_over): its seconds, then its film name."""
    tmp = os.path.join(out_dir, "w%06d.png" % film_frame)
    s, e, c = R.render_frame(scene, frame, tmp, saver)
    st["seek"] += s
    st["evaluate"] += e
    st["capture"] += c
    if R.written(tmp) is None:
        raise fail("blender_render_failed", "Frame %d rendered but wrote no image." % film_frame, "Check the log tail in this error.", frame=film_frame, stage="range")
    return R.hand_over(out_dir, film_frame, tmp, s + e + c, device)


def _held(out_dir, film_frame, before, device):
    """Hand frame `film_frame` over as a copy of the frame before (`before`, already handed over), or None when it cannot be copied."""
    t0 = time.perf_counter()
    tmp = os.path.join(out_dir, "w%06d.png" % film_frame)
    try:
        shutil.copyfile(before, tmp)
    except OSError:
        return None
    return R.hand_over(out_dir, film_frame, tmp, time.perf_counter() - t0, device)


def _range_holds(scene):
    """Which frames of a per-frame range may copy the frame before (hold.py), from the scene as the preset left it."""
    namespace = {k: v for k, v in bpy.app.driver_namespace.items() if k not in BASELINE_NAMESPACE}
    return HOLD.Holds.of(scene, bpy.data, bpy.app.handlers, _runner_handlers(), quiet=L.QUIET_LISTS, namespace=namespace, timers=list(FILM_TIMERS))


def _frames(scene, first, a, n, out_dir, saver, st, device, from_k):
    """A call per frame; from frame `from_k` of the range on, a frame hold.py proves draws what the frame before drew is a copy
    of it. The scene is read for that only once the frames before `from_k` have rendered, so a range's first frame starts as soon
    as it always did. Returns (paths, copies)."""
    frames = []
    held = 0
    holds = None
    for k in range(n):
        path = None
        if k == from_k:
            holds = _range_holds(scene)
        if holds is not None and holds.same(first + k - 1, first + k):
            path = _held(out_dir, a + k, frames[-1], device)
        if path is None:
            path = _frame(scene, first + k, a + k, out_dir, saver, st, device)
        else:
            held += 1
        frames.append(path)
    return frames, held


def range_(state, req):
    _need_loaded(state)
    scene = bpy.context.scene
    if scene.camera is None:
        raise fail("blender_no_camera", "The scene has no camera, so nothing can render.", "Add a camera: from montage import camera.", stage="range")
    a, b = int(req["from"]), int(req["to"])
    first = _scene_frame(scene, a)
    _scene_frame(scene, b - 1)
    preset = req.get("preset") or "final"
    os.makedirs(req["outDir"], exist_ok=True)
    saver = R.Saver()
    frames = []
    st = {"seek": 0.0, "evaluate": 0.0, "capture": 0.0}
    found = []
    loop = None
    held = 0
    try:
        R.seek(scene, first)
        # A range that continues a shot whose earlier frames rendered in another process draws its first frame as the shot's later
        # frames were drawn: Blender's GPU module set up first, as a range's first render sets it up for the frames after it.
        if req.get("continues"):
            R.set_up_gpu()
        report = _apply(scene, preset, saver, "range", still=False, full_size=bool(req.get("fullSize")))
        device = report.get("device")
        asked = L.asks_one_call(scene)
        if asked:
            loop, found, says = _one_call_way(scene, b - a)
            report["settings"].append(says)
        if loop is not None and loop["way"] == "one call":
            frames = _one_call(state, scene, first, b - a, a, req["outDir"], saver, st, loop, device)
        else:
            try:
                # The range's first frame is copied only where a range that continues set Blender's GPU module up before it, as
                # its later frames are drawn (render.gpu_ready); otherwise the first copy can be of its second frame.
                frames, held = _frames(scene, first, a, b - a, req["outDir"], saver, st, device, 1 if req.get("continues") else 2)
                # Where the loop leaves the scene: at the range's last frame, even when that frame was a copy.
                if held and scene.frame_current != first + (b - a) - 1:
                    scene.frame_set(first + (b - a) - 1)
            except RunnerError as e:
                if found:
                    _with_refusals(e.info, found)
                raise
            except Exception as e:  # noqa: BLE001 - carry refusal reasons when fallback fails
                if found:
                    raise RunnerError(_with_refusals(errors.describe(e, state.roots_for_errors(), "range"), found)) from None
                raise
        w, h = D.size_of(scene)
    finally:
        saver.restore()
    out = {"frames": frames, "width": w, "height": h, "preset": report, "stages": {k: _ms(v) for k, v in st.items()}}
    if loop is not None:
        out["loop"] = loop
    if found:
        out["findings"] = found
    if held:
        out["held"] = held
    return out


def _runner_handlers():
    """Each handler list's objects that are Blender's (there when the runner started) or the runner's."""
    own = {}
    for name, fns in BASELINE_OBJECTS.items():
        own[name] = list(fns)
    for name, fn in (("render_pre", R._pre), ("render_stats", R._stats)):
        own.setdefault(name, []).append(fn)
    return own


def _one_call_way(scene, n):
    """For a film that asked for one call (loop.py): ({"way": "one call" or "frames", "reasons": [codes],
    "firstAlone"?}, findings for the refusals, a settings line)."""
    engine = scene.render.engine
    if engine not in L.ONE_CALL_ENGINES:
        return {"way": "frames", "reasons": ["blender_one_call_engine"]}, [], "a render call per frame: %s renders that way (use_persistent_data is Cycles' way to keep the scene between frames)" % engine
    if n < 2:
        return {"way": "frames", "reasons": []}, [], "one frame: a single render"
    why = L.refusals(scene, bpy.app.handlers, _runner_handlers())
    if why:
        found = [{"level": "look", "code": x["code"], "message": 'The film asked for one render call (scene["%s"]), and this range rendered a call per frame instead: %s.' % (L.ONE_CALL_KEY, x["message"]), "hint": x["hint"]} for x in why]
        return {"way": "frames", "reasons": [x["code"] for x in why]}, found, "a render call per frame although the film asked for one call: %s" % why[0]["message"]
    # Before Blender's GPU module is set up the loop's first render evaluates subdivision on the CPU
    # and its later ones on the GPU (R.gpu_ready); rendering the first frame alone sets it up as the
    # loop's first render did, so one call draws the rest as the loop did.
    alone = not R.gpu_ready()
    if alone and n < 3:
        return {"way": "frames", "reasons": [], "firstAlone": True}, [], "a render call per frame: the first renders alone (Blender's GPU module is not set up yet), which leaves one"
    says = "the first frame alone (Blender's GPU module is not set up yet), then %d frames in one render call" % (n - 1) if alone else "the %d frames in one render call" % n
    return {"way": "one call", "reasons": [], "firstAlone": alone}, [], says + ' (scene["%s"])' % L.ONE_CALL_KEY


def _one_call(state, scene, first, n, a, out_dir, saver, st, loop, device=None):
    k0 = 1 if loop["firstAlone"] else 0
    frames = []
    delivered = []
    try:
        for k in range(k0):
            frames.append(_frame(scene, first + k, a + k, out_dir, saver, st, device))
            delivered.append(a + k)
        more, got = R.render_range(scene, first + k0, n - k0, out_dir, a + k0, saver, device)
    except R.NamingFailed as e:
        kept = _delivered_words(delivered + e.delivered)
        raise fail("blender_render_failed", "Frame %d rendered but its image could not be given its name (%s: %s); %s." % (e.frame, type(e.error).__name__, e.error, kept), "Check that the render folder is writable and has space.", frame=e.frame, stage="range")
    except R.FramesMissing as e:
        why = ", ".join(e.result) or "nothing"
        msg = (
            "The render call was cancelled before frame %d wrote an image (Blender returned %s)." % (e.missing[0], why)
            if "CANCELLED" in e.result
            else "Frame %d rendered but wrote no image (the render call returned %s)." % (e.missing[0], why)
        )
        raise fail("blender_render_failed", msg, "Check the log tail in this error.", frame=e.missing[0], stage="range")
    except R.RenderCancelled as e:
        why = ", ".join(e.result) or "nothing"
        msg = (
            "The render call was cancelled (Blender returned %s) even though every frame file was written." % why
            if "CANCELLED" in e.result
            else "The render call did not finish (Blender returned %s) even though every frame file was written." % why
        )
        raise fail("blender_render_failed", msg, "Check the log tail in this error.", stage="range")
    except RunnerError:
        raise
    except Exception as e:  # noqa: BLE001 - a render that raises names the first frame it had not written, and no frame when every file was written
        info = errors.describe(e, state.roots_for_errors(), "range")
        unwritten = next((a + k for k in range(n) if not os.path.exists(os.path.join(out_dir, "f%06d.png" % (a + k)))), None)
        if unwritten is not None:
            info.setdefault("frame", unwritten)
        raise RunnerError(info) from None
    for k in st:
        st[k] += got[k]
    return frames + more

def exec_(state, req):
    _need_loaded(state)
    state.modified = True
    state.checked_still = None
    g = {"__name__": "__montage_exec__", "bpy": bpy}
    try:
        exec(compile(req["code"], "<exec>", "exec"), g)
    except Exception as e:  # noqa: BLE001
        raise RunnerError(errors.describe(e, [state.root] if state.root else [], "exec")) from None
    res = g.get("result")
    return {"result": res if isinstance(res, (int, float, str, bool, list, dict, type(None))) else repr(res)}


def quit_(_state, _req):
    return {}


HANDLERS = {"hello": hello, "load": load, "describe": describe, "inspect": inspect, "still": still, "range": range_, "exec": exec_, "quit": quit_}
