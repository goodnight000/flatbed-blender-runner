# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether a scene's frames can be rendered apart: in chunks, out of order, on other machines.

A chunk renders from a fresh load at its first frame, so a frame must depend on its scene and its
frame number alone. Two things break that, and each is a reason here:
- a simulation whose cache is not baked (cloth, soft body, rigid body, fluid, dynamic paint,
  emitted particles, a geometry-nodes simulation zone): Blender steps it from the frames before;
- a handler that keeps state between frames, on any list Blender runs around a frame (frame change,
  depsgraph update, render init, pre, post, write, stats, complete and cancel, the compositor's: every
  list but those a render never runs, which the caller names), or a function a driver can call from
  bpy.app.driver_namespace: it assigns a global or a variable of the function around it, changes a
  list, dict, set or object it reaches through those, adds to an attribute (`x.y += ...`), reads a
  value and then writes the same one back (`x.y = x.y + ...`, through a name or a constant index),
  reads and writes custom properties, or is a method or callable object whose attributes can hold state.
What a handler keeps where this cannot see (a file, a property written under one name and read
under another) is not found.
Nothing here sets a frame or evaluates the scene: asking changes nothing a render then draws.
"""
import collections
import dis
import functools
import types

MUTATORS = frozenset(["append", "extend", "insert", "pop", "popleft", "appendleft", "extendleft", "clear", "update", "setdefault", "add", "remove", "discard", "popitem", "sort", "reverse", "rotate", "__setitem__", "__delitem__", "__iadd__"])
SUBSCR_READ = ("BINARY_SUBSCR",)
_LOADS = ("LOAD_GLOBAL", "LOAD_DEREF", "LOAD_NAME", "LOAD_CLASSDEREF")
# Where an attribute path starts: a name of any kind (the fused two-local loads push their second name last).
_PATH_STARTS = _LOADS + ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW")
_CONSTS = ("LOAD_CONST", "LOAD_SMALL_INT")
_TRUSTED_MODULES = ("bpy", "bpy_types", "bpy_extras", "mathutils", "builtins", "numpy", "math", "random", "montage")


def _mutable(v):
    if isinstance(v, (list, dict, set, bytearray, collections.deque)):
        return True
    if isinstance(v, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type, functools.partial)):
        return False
    mod = (getattr(type(v), "__module__", "") or "").split(".")[0]
    return mod not in _TRUSTED_MODULES and hasattr(v, "__dict__")


def _film_function(v):
    """A Python function of the film's own code: one a handler's state may hide in."""
    if not isinstance(v, types.FunctionType):
        return False
    mod = (getattr(v, "__module__", "") or "").split(".")[0]
    return mod not in _TRUSTED_MODULES


def _codes(code):
    yield code
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from _codes(c)


def _inplace(ins):
    if ins.opname.startswith("INPLACE_"):
        return True
    return ins.opname == "BINARY_OP" and isinstance(ins.argrepr, str) and ins.argrepr.endswith("=") and ins.argrepr not in ("==", "!=", "<=", ">=")


def _subscr_read(ins):
    return ins.opname in SUBSCR_READ or (ins.opname == "BINARY_OP" and ins.argrepr == "[]")


def _read_then_written(ins):
    """The first attribute or item path the code reads and later stores to, as text (`cube.location.x`), or None.

    Each path is the run of loads that names it: a name, then attributes and constant indexes. A path read before any store to it
    and then stored is a value carried from the frame before (`x.y = x.y + 0.1`), however the new value was made from it.
    """
    path = None  # the path the instruction before left on the stack
    index = None  # (path, constant) when the instruction before loaded a constant after a path
    read, written = set(), set()
    for x in ins:
        op = x.opname
        here, keyed = None, None
        if op in _PATH_STARTS:
            here = x.argval[-1] if isinstance(x.argval, tuple) else x.argval
        elif op in ("LOAD_ATTR", "LOAD_METHOD") and path is not None:
            here = "%s.%s" % (path, x.argval)
        elif op in _CONSTS and path is not None and isinstance(x.argval, (int, str)) and not isinstance(x.argval, bool):
            keyed = (path, x.argval)
        elif _subscr_read(x) and index is not None:
            here = "%s[%r]" % index
        elif op == "STORE_ATTR" and path is not None:
            target = "%s.%s" % (path, x.argval)
            if target in read:
                return target
            written.add(target)
        elif op == "STORE_SUBSCR" and index is not None:
            target = "%s[%r]" % index
            if target in read:
                return target
            written.add(target)
        if here is not None and here not in written:
            read.add(here)
        path, index = here, keyed
    return None


def _resolve(fn, name, code):
    """The value a load of `name` in `code` sees, through the function's closure, its globals and builtins."""
    free = code.co_freevars
    cells = getattr(fn, "__closure__", None) or ()
    if name in free and code is fn.__code__:
        try:
            return True, cells[free.index(name)].cell_contents
        except (ValueError, IndexError):
            return False, None
    g = getattr(fn, "__globals__", {})
    if name in g:
        return True, g[name]
    return False, None


def handler_state(fn, depth=0, seen=None):
    """Why handler `fn` keeps state between frames, in words, or None."""
    seen = set() if seen is None else seen
    if id(fn) in seen or depth > 4:
        return None
    seen.add(id(fn))
    if isinstance(fn, functools.partial):
        if any(_mutable(a) for a in list(fn.args) + list((fn.keywords or {}).values())):
            return "it is a partial holding a list, dict, set or object, which can keep state"
        return handler_state(fn.func, depth + 1, seen)
    if isinstance(fn, types.MethodType):
        return "it is a method of %s, whose attributes can keep state" % type(fn.__self__).__name__
    if not isinstance(fn, types.FunctionType):
        if callable(fn) and hasattr(fn, "__dict__"):
            return "it is a callable %s object, whose attributes can keep state" % type(fn).__name__
        return "Montage cannot read its code"
    name = getattr(fn, "__qualname__", fn.__name__)
    for d in list(fn.__defaults__ or ()) + list((fn.__kwdefaults__ or {}).values()):
        if _mutable(d):
            return "%s has a default argument that is a list, dict, set or object, which keeps state between calls" % name
    for code in _codes(fn.__code__):
        ins = list(dis.get_instructions(code))
        recent = []  # (index, name) of loads of state the function reaches
        written, read = set(), set()
        for i, x in enumerate(ins):
            op = x.opname
            if op in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                return "%s assigns the global %s" % (name, x.argval)
            if op in ("STORE_DEREF", "DELETE_DEREF") and x.argval in code.co_freevars:
                return "%s assigns %s of the function around it (nonlocal)" % (name, x.argval)
            if op in _LOADS:
                ok, v = _resolve(fn, x.argval, code)
                if ok and _mutable(v):
                    recent.append((i, x.argval))
                if ok and _film_function(v) and v is not fn:
                    why = handler_state(v, depth + 1, seen)
                    if why:
                        return why
            if op in ("LOAD_ATTR", "LOAD_METHOD") and x.argval in MUTATORS and recent and recent[-1][0] == i - 1:
                return "%s changes %s (%s.%s)" % (name, recent[-1][1], recent[-1][1], x.argval)
            if op in ("STORE_SUBSCR", "DELETE_SUBSCR") and recent and recent[-1][0] >= i - 3:
                return "%s writes into %s" % (name, recent[-1][1])
            if op == "STORE_ATTR" and recent and recent[-1][0] == i - 1:
                return "%s sets %s.%s" % (name, recent[-1][1], x.argval)
            if _inplace(x) and any(y.opname in ("STORE_ATTR", "STORE_SUBSCR") for y in ins[i + 1 : i + 4]):
                return "%s adds to a value it keeps on an attribute or item (x += ...), so each frame builds on the one before" % name
            prev = ins[i - 1] if i else None
            key = prev.argval if prev is not None and prev.opname == "LOAD_CONST" and isinstance(prev.argval, str) else None
            if key is not None and op == "STORE_SUBSCR":
                written.add(key)
            if key is not None and _subscr_read(x):
                read.add(key)
            if op in ("LOAD_ATTR", "LOAD_METHOD") and x.argval == "get":
                k = next((y.argval for y in ins[i + 1 : i + 3] if y.opname == "LOAD_CONST" and isinstance(y.argval, str)), None)
                if k is not None:
                    read.add(k)
        both = sorted(written & read)
        if both:
            return "%s reads and writes the custom property %r, which carries a value from one frame to the next" % (name, both[0])
        again = _read_then_written(ins)
        if again:
            return "%s reads %s and writes it back (x.y = x.y + ...), so each frame builds on the one before" % (name, again)
    for v in (c.cell_contents for c in (fn.__closure__ or ()) if _filled(c)):
        if _film_function(v) and v is not fn:
            why = handler_state(v, depth + 1, seen)
            if why:
                return why
    return None


def _filled(cell):
    try:
        cell.cell_contents
        return True
    except ValueError:
        return False


def _has_sim_zone(tree, seen=None):
    seen = set() if seen is None else seen
    if tree is None or id(tree) in seen:
        return False
    seen.add(id(tree))
    for n in getattr(tree, "nodes", ()):
        if getattr(n, "bl_idname", "") in ("GeometryNodeSimulationOutput", "GeometryNodeSimulationInput"):
            return True
        if getattr(n, "type", "") == "GROUP" and _has_sim_zone(getattr(n, "node_tree", None), seen):
            return True
    return False


def _baked(cache):
    return bool(getattr(cache, "is_baked", False))


def unbaked(scene):
    """Each simulation of the scene Blender would step from the frames before: (object, what)."""
    out = []
    rbw = getattr(scene, "rigidbody_world", None)
    if rbw is not None and getattr(rbw, "enabled", False) and getattr(rbw, "collection", None) is not None and len(rbw.collection.objects) and not _baked(rbw.point_cache):
        out.append((None, "the rigid body world"))
    for ob in scene.objects:
        for m in getattr(ob, "modifiers", ()):
            if not getattr(m, "show_render", True):
                continue
            t = m.type
            if t in ("CLOTH", "SOFT_BODY") and not _baked(m.point_cache):
                out.append((ob.name, "its %s simulation" % ("cloth" if t == "CLOTH" else "soft body")))
            elif t == "DYNAMIC_PAINT" and getattr(m, "canvas_settings", None) is not None:
                if any(not _baked(s.point_cache) for s in m.canvas_settings.canvas_surfaces):
                    out.append((ob.name, "its dynamic paint canvas"))
            elif t == "FLUID" and getattr(m, "fluid_type", "") == "DOMAIN":
                d = m.domain_settings
                if not any(getattr(d, a, False) for a in ("has_cache_baked_data", "has_cache_baked_any")):
                    out.append((ob.name, "its fluid domain"))
            elif t == "PARTICLE_SYSTEM":
                ps = m.particle_system
                static_hair = ps.settings.type == "HAIR" and not getattr(ps, "use_hair_dynamics", False)
                if not static_hair and not _baked(ps.point_cache):
                    out.append((ob.name, "its particle system %s" % ps.name))
            elif t == "NODES" and _has_sim_zone(getattr(m, "node_group", None)):
                # Blender 5.3's NodesModifierBake has no baked flag (only where and how it bakes), so a zone is always a reason.
                out.append((ob.name, "its geometry nodes simulation"))
    return out


def film_handlers(handlers, is_blenders, quiet=()):
    """The handlers a film registered on every list but `quiet` (those a render never runs): (list name, handler)."""
    out = []
    for lst in sorted(dir(handlers)):
        fns = getattr(handlers, lst, None)
        if lst.startswith("_") or lst in quiet or not isinstance(fns, list):
            continue
        for fn in fns:
            if not is_blenders(fn):
                out.append((lst, fn))
    return out


def split_safety(scene, handlers, is_blenders, quiet=(), namespace=None):
    """{"safe": bool, "reasons": [...]}: whether the scene's frames render the same apart as in one run.
    `namespace`: what the film put in bpy.app.driver_namespace, whose functions a driver may call on every frame."""
    reasons = []
    for obj, what in unbaked(scene):
        r = {"code": "blender_unbaked_simulation", "message": ("%s has %s, not baked, so each frame depends on the frames before it." % (obj, what)) if obj else ("The scene has %s, not baked, so each frame depends on the frames before it." % what), "hint": "Bake it (Physics properties, Bake) or render the element in one piece."}
        if obj:
            r["object"] = obj
        reasons.append(r)
    for lst, fn in film_handlers(handlers, is_blenders, quiet):
        why = handler_state(fn)
        if why:
            reasons.append({"code": "blender_stateful_handler", "message": "A %s handler (%s) keeps state between frames: %s." % (lst, getattr(fn, "__qualname__", repr(fn)), why), "hint": "Compute everything a frame shows from scene.frame_current alone, or render the element in one piece."})
    for name, fn in sorted((namespace or {}).items(), key=lambda kv: str(kv[0])):
        why = handler_state(fn) if callable(fn) and not isinstance(fn, type) else None
        if why:
            reasons.append({"code": "blender_stateful_driver", "message": "The driver function %r (bpy.app.driver_namespace) keeps state between frames: %s." % (name, why), "hint": "Compute what a driver returns from its inputs and the frame alone, or render the element in one piece."})
    return {"safe": not reasons, "reasons": reasons}
