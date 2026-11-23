# SPDX-License-Identifier: GPL-3.0-or-later
"""Exceptions as data an agent can act on: type, message, the project's own traceback frames,
file, line, source line, stage, and a hint (closest names for a KeyError or AttributeError,
temp_override or the data API for an operator's context failure)."""
import ast
import difflib
import os
import re
import traceback

_KEY = re.compile(r'key "(.*)" not found')
_DATA_COLL = re.compile(r"bpy\.data\.(\w+)\[")

# Blender API changes that agents trained on older Blender keep hitting (each one was hit in the
# agent eval, docs/research/blender-for-agents.md, or is its sibling; the colour space and PLY
# entries match Blender 5.3's own messages, probed when the pin moved). For these the closest-name
# hint misleads ("did you mean users?" for Action.fcurves), so the hint says what changed.
DRIFT = [
    (r"BLENDER_EEVEE_NEXT", "Blender 5 renamed the engine back: scene.render.engine = 'BLENDER_EEVEE' (montage.scene.shot(engine=\"eevee\") sets it)."),
    (r"'Action' object has no attribute 'fcurves'", "Blender 5 actions are layered: montage.scene.key(ob, path, {frame: value}, ease=...) keys and eases for you; in bpy, bpy_extras.anim_utils.action_get_channelbag_for_slot(action, ob.animation_data.action_slot).fcurves."),
    (r'"NISHITA" not found', "Blender 5 renamed the Nishita sky: sky_type = 'MULTIPLE_SCATTERING' (or montage.scene.sky(\"golden\") or sky(\"dusk\"))."),
    (r"'SceneEEVEE' object has no attribute '(use_bloom|bloom_\w+)'", "EEVEE lost bloom in Blender 4.2: bloom is the compositor's Glare node now; montage.scene.film(bloom=0.5) builds it."),
    (r"'SceneEEVEE' object has no attribute '(use_gtao|gtao_\w+|use_ssr\w*|use_soft_shadows|shadow_cube_size|shadow_cascade_size|use_volumetric_lights)'", "EEVEE's settings changed in Blender 4.2: ambient occlusion and reflections come from scene.eevee.use_raytracing; shadows are scene.eevee.use_shadows and shadow_resolution_scale."),
    (r"'SceneEEVEE' object has no attribute 'use_motion_blur'", "Motion blur moved in Blender 4.2: scene.render.use_motion_blur."),
    (r"'Scene' object has no attribute 'node_tree'", "Blender 5 compositing is a node group: tree = bpy.data.node_groups.new(\"Film\", \"CompositorNodeTree\"); scene.compositing_node_group = tree (since Blender 5.3 the active entry of scene.compositor_effects); its output is a NodeGroupOutput. montage.scene.film(grade=..., vignette=..., build=...) builds it for you."),
    (r"Node type CompositorNodeComposite undefined", "Blender 5 removed the Composite node: the compositor group's output is a NodeGroupOutput after tree.interface.new_socket(\"Image\", in_out=\"OUTPUT\", socket_type=\"NodeSocketColor\"). montage.scene.film(...) builds it."),
    (r"Node type CompositorNodeMixRGB undefined", "Blender 5's compositor mixes with ShaderNodeMix: data_type = 'RGBA', inputs by identifier A_Color, B_Color, Factor_Float, output Result_Color."),
    (r"'CompositorNodeColorBalance' object has no attribute", "Blender 5 moved Color Balance's settings to inputs: the colour wheels are the inputs with identifiers 'Color Lift', 'Color Gamma' and 'Color Gain' (inputs['Lift'] is the float one). montage.scene.film(grade=\"teal-orange\") sets them."),
    (r"NodeSocketFloat\w*\.default_value expected a float type, not tuple", "Blender 5 nodes can have two inputs with one name, a float and a colour (Color Balance's Lift, Mix's A): pick one by identifier, such as node.inputs['Color Lift']; [s.identifier for s in node.inputs] lists them."),
    (r"Node type ShaderNodeTexMusgrave undefined", "Blender 4.1 merged Musgrave into Noise Texture: use ShaderNodeTexNoise (its noise_type gives fBM, multifractal and ridged)."),
    (r"'Mesh' object has no attribute 'use_auto_smooth'", "Blender 4.1 removed auto smooth: mesh.shade_smooth() with a Smooth by Angle modifier, or mesh.shade_smooth_by_angle()."),
    (r"'Material' object has no attribute '(blend_method|shadow_method)'", "Blender 4.2 replaced blend_method with material.surface_render_method ('DITHERED' or 'BLENDED')."),
    (r'enum "(Non-Color Data|Linear|Raw)" not found', "Older colour space names are gone: 'Non-Color' (for Non-Color Data and Raw), 'Linear Rec.709' (for Linear). Blender 5.3 also takes the standard id, which works under any OpenColorIO config: image.colorspace_settings.interop_id = 'data' or 'lin_rec709_scene'."),
    (r"enum \"[^\"]*\" not found in \('NONE', 'blender:", "interop_id (Blender 5.3) takes a Color Interop Forum id, not a colour space's name: 'data' (Non-Color), 'lin_rec709_scene' (Linear Rec.709), 'srgb_rec709_display' (sRGB); the name stays in colorspace_settings.name."),
    (r'operator "bpy\.ops\.import_(mesh|scene)\.(ply|spz)" error, could not be found', "Blender 4 moved PLY import to bpy.ops.wm.ply_import(filepath=...), and Blender 5.3 adds bpy.ops.wm.spz_import(filepath=...). A Gaussian splat PLY or SPZ imports as a point cloud whose type is 'GAUSSIAN_SPLAT', which Workbench, EEVEE and Cycles render."),
    (r'key "(Specular|Emission|Transmission|Subsurface|Clearcoat|Clearcoat Roughness|Sheen)" not found', "Blender 4 renamed Principled BSDF inputs: Specular IOR Level, Emission Color, Transmission Weight, Subsurface Weight, Coat Weight, Coat Roughness, Sheen Weight. montage.scene.look(...) takes the old names too."),
]


def drift_hint(message):
    """What changed in Blender's API, for an error that an older API's code raises."""
    for pattern, hint in DRIFT:
        if re.search(pattern, message):
            return hint
    return None


def _rel(path, roots):
    try:
        real = os.path.realpath(path)
    except Exception:  # noqa: BLE001
        return None
    for r in roots:
        if real.startswith(r + os.sep):
            return real[len(r) + 1 :].replace(os.sep, "/")
    return None


def _source_line(path, line):
    try:
        with open(path, encoding="utf-8") as f:
            for i, text in enumerate(f, 1):
                if i == line:
                    return text.rstrip("\n").strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def project_frames(tb, roots):
    """The traceback frames in project files, innermost last, with the frame objects."""
    out = []
    while tb is not None:
        f = tb.tb_frame
        rel = _rel(f.f_code.co_filename, roots)
        if rel is not None:
            out.append((rel, tb.tb_lineno, f.f_code.co_name, f))
        tb = tb.tb_next
    return out


def _safe_eval(node, frame):
    """Evaluate a Name / Attribute / constant-Subscript chain in `frame`, never a call."""
    if isinstance(node, ast.Name):
        if node.id in frame.f_locals:
            return frame.f_locals[node.id]
        if node.id in frame.f_globals:
            return frame.f_globals[node.id]
        import builtins

        return getattr(builtins, node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_safe_eval(node.value, frame), node.attr)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return _safe_eval(node.value, frame)[node.slice.value]
    raise ValueError("not a plain name")


def closest(word, names, n=3, cutoff=0.4):
    """Closest names, ranking a shared prefix and a case-only difference above difflib's ratio alone."""
    low = word.lower()
    scored = []
    for name in set(names):
        s = difflib.SequenceMatcher(None, word, name).ratio()
        nl = name.lower()
        if nl == low:
            s += 1.0
        elif nl.startswith(low) or low.startswith(nl):
            s += 0.2
        if s >= cutoff:
            scored.append((-s, name))
    return [name for _s, name in sorted(scored)[:n]]


def _names_of(container):
    try:
        if hasattr(container, "keys"):
            return [str(k) for k in container.keys()]
    except Exception:  # noqa: BLE001
        pass
    try:
        return [str(x.name) for x in container if hasattr(x, "name")]
    except Exception:  # noqa: BLE001
        return []


def _attrs_of(obj):
    names = set(n for n in dir(obj) if not n.startswith("_"))
    try:
        names.update(p.identifier for p in obj.bl_rna.properties)
    except Exception:  # noqa: BLE001
        pass
    names.discard("bl_rna")
    names.discard("rna_type")
    return sorted(names)


def _parse_line(source):
    try:
        return ast.parse(source.strip().rstrip(":") if source else "", mode="exec")
    except SyntaxError:
        try:
            return ast.parse((source or "").strip() + " pass")
        except SyntaxError:
            return None


def _key_hint(e, frame, source):
    m = _KEY.search(str(e))
    key = m.group(1) if m else (e.args[0] if e.args and isinstance(e.args[0], str) else None)
    if key is None:
        return None, []
    names, where = [], None
    tree = _parse_line(source) if frame is not None else None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == key:
                try:
                    names = _names_of(_safe_eval(node.value, frame))
                    where = ast.unparse(node.value)
                    break
                except Exception:  # noqa: BLE001
                    continue
    if not names and source:
        mc = _DATA_COLL.search(source)
        if mc:
            import bpy

            coll = getattr(bpy.data, mc.group(1), None)
            if coll is not None:
                names, where = _names_of(coll), "bpy.data." + mc.group(1)
    if not names:
        return None, []
    close = closest(key, names)
    listing = ", ".join('"%s"' % n for n in names[:12]) + (" and %d more" % (len(names) - 12) if len(names) > 12 else "")
    if close:
        hint = 'There is no "%s" in %s. Did you mean %s? It holds: %s.' % (key, where, " or ".join('"%s"' % c for c in close), listing)
    else:
        hint = 'There is no "%s" in %s. It holds: %s.' % (key, where, listing)
    return hint, close


def _attr_hint(e, frame, source):
    name = getattr(e, "name", None)
    obj = getattr(e, "obj", None)
    if name is None:
        m = re.search(r"attribute '([^']+)'", str(e)) or re.search(r'attribute "([^"]+)"', str(e))
        name = m.group(1) if m else None
    if name is None:
        return None, []
    if obj is None and frame is not None:
        tree = _parse_line(source)
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == name:
                    try:
                        obj = _safe_eval(node.value, frame)
                        break
                    except Exception:  # noqa: BLE001
                        continue
    if obj is None:
        return None, []
    close = closest(name, _attrs_of(obj), cutoff=0.5)
    kind = type(obj).__name__
    if close:
        return "%s has no attribute %s. Did you mean %s?" % (kind, name, " or ".join(close)), close
    return None, []


def _name_hint(e, frame):
    m = re.search(r"name '([^']+)' is not defined", str(e))
    if not m or frame is None:
        return None, []
    import builtins

    pool = list(frame.f_globals) + list(frame.f_locals) + dir(builtins)
    close = difflib.get_close_matches(m.group(1), pool, n=3, cutoff=0.6)
    if close:
        return "%s is not defined here. Did you mean %s? Imports at the top of the script count too." % (m.group(1), " or ".join(close)), close
    return "%s is not defined. Import it, or check the spelling." % m.group(1), []


def _runtime_hint(e):
    msg = str(e)
    if "context is incorrect" in msg or "poll()" in msg or re.search(r"Operator bpy\.ops\.\w+\.\w+", msg):
        return (
            "An operator refused to run: in background mode there is no window, so its context check failed. "
            "Use the data API instead (bpy.data.objects.new, ob.modifiers.new, bmesh, or montage's primitive/material helpers), "
            "or run it inside `with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):`."
        )
    if "OpenGL render in background" in msg or "no opengl context" in msg:
        return "Viewport (OpenGL) renders do not exist in background mode. Ask still for preset 'layout' (Workbench) instead."
    return None


def describe(e, roots, stage):
    tb = e.__traceback__
    frames = project_frames(tb, roots)
    info = {"code": "blender_script_error" if stage == "load" else "blender_%s_failed" % stage, "type": type(e).__name__, "message": str(e), "stage": stage}
    if isinstance(e, SyntaxError) and e.filename:
        rel = _rel(e.filename, roots)
        info.update({"file": rel or os.path.basename(e.filename), "line": e.lineno, "source": (e.text or "").strip(), "column": e.offset})
        info["frames"] = [{"file": info["file"], "line": e.lineno, "function": "<module>", "source": info["source"]}]
        info["hint"] = "Fix the syntax at %s:%s%s." % (info["file"], e.lineno, ", column %s" % e.offset if e.offset else "")
        return info
    info["frames"] = [{"file": rel, "line": line, "function": fn, "source": _source_line(f.f_code.co_filename, line)} for rel, line, fn, f in frames]
    frame = None
    if frames:
        rel, line, _fn, frame = frames[-1]
        info.update({"file": rel, "line": line, "source": info["frames"][-1]["source"]})
    else:
        last = traceback.extract_tb(tb)[-1:] if tb else []
        if last:
            info["where"] = "%s:%s" % (last[0].filename, last[0].lineno)
    hint, close = None, []
    source = info.get("source")
    try:
        if isinstance(e, KeyError):
            hint, close = _key_hint(e, frame, source)
        elif isinstance(e, AttributeError):
            hint, close = _attr_hint(e, frame, source)
        elif isinstance(e, NameError):
            hint, close = _name_hint(e, frame)
        elif isinstance(e, ModuleNotFoundError):
            hint = (
                "Only Python files inside film/ (next to the entry script) and Montage's own helpers (`from montage import ...`) can be imported, "
                "plus Blender's bundled Python. pip packages installed elsewhere are not available."
            )
        elif isinstance(e, RuntimeError):
            hint = _runtime_hint(e)
    except Exception:  # noqa: BLE001 - a hint must never hide the error
        hint = None
    drift = drift_hint(str(e))
    if drift:
        # A rename keeps the closest names (they list the new ones); a removal's guesses mislead.
        hint = drift + (" " + hint if hint and isinstance(e, KeyError) else "")
        if not isinstance(e, KeyError):
            close = []
        info["apiChanged"] = True
    if close:
        info["suggestions"] = close
    loc = "%s:%s" % (info["file"], info["line"]) if "file" in info else "the script"
    info["hint"] = hint or "Fix the %s at %s and call still again." % (info["type"], loc)
    return info
